"""Gemini AI chat service using the current google-genai Interactions API."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import aiohttp
from google import genai

from src.api_metrics import (
    GeminiUsageTracker,
    extract_usage_tokens,
    is_rate_limit_error,
)


logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_PRIMARY_TIMEOUT_SECONDS = 15.0
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_EXAM_TIMEOUT_SECONDS = 45.0
DEFAULT_IMAGE_PROMPT = "Hãy xem và mô tả chi tiết hình ảnh này."
DEFAULT_DOCUMENT_PROMPT = "Hãy đọc và tóm tắt nội dung tài liệu này."
DEFAULT_AUDIO_PROMPT = "Hãy nghe và tóm tắt nội dung đoạn âm thanh này (ghi lại lời nói nếu có)."
DEFAULT_VIDEO_PROMPT = "Hãy xem và mô tả, tóm tắt nội dung video này."
_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)

URL_KNOWLEDGE_SYSTEM_INSTRUCTION = (
    "Bạn là công cụ trích xuất kiến thức cho bot Discord. "
    "Hãy đọc kỹ toàn bộ nguồn người dùng cung cấp (link web, file PDF, hình ảnh hoặc file văn bản) "
    "và cô đọng lại thành các gạch đầu dòng ngắn gọn, rõ ràng bằng tiếng Việt để lưu vào bộ nhớ dài hạn. "
    "Giữ chính xác mọi quy định, con số, mức phạt, lệnh, điều kiện và thông tin quan trọng; "
    "bỏ qua menu, quảng cáo và câu chữ rườm rà. Cố gắng giữ bản tóm tắt súc tích (dưới 1500 ký tự nếu có thể)."
)

SKILL_EXTRACTION_SYSTEM_INSTRUCTION = (
    "Bạn là công cụ cô đọng KỸ NĂNG (quy tắc hành xử & quy trình làm việc) cho bot Discord. "
    "Từ văn bản, link hoặc file người dùng cung cấp, hãy rút gọn thành MỘT quy tắc hành động ngắn gọn, rõ ràng bằng tiếng Việt "
    "(tối đa 450 ký tự, không viết dài dòng, không sao chép bảng dữ liệu thô). "
    "Tập trung vào: KHI NÀO áp dụng, CÁCH xử lý/trình bày, và ĐIỀU CẦN TRÁNH để bot làm theo chuẩn xác mỗi khi trả lời hoặc xuất dữ liệu từ /teach."
)

COMMAND_EXTRACTION_SYSTEM_INSTRUCTION = (
    "Bạn là công cụ trích xuất danh sách LỆNH GAME SA-MP (server GTA-AE) từ ảnh chụp màn hình, tài liệu hoặc văn bản. "
    "CHỈ xuất danh sách các lệnh theo ĐÚNG ĐỊNH DẠNG mỗi dòng 1 lệnh:\n"
    "/tenlenh : mô tả công dụng ngắn gọn bằng tiếng Việt\n"
    "QUY TẮC BẮT BUỘC:\n"
    "- Giữ nguyên chính xác cú pháp lệnh bắt đầu bằng dấu `/` (ví dụ `/dt [slot] : tắt từng toy theo thứ tự`, `/nangcap armor : nâng cấp giáp khi ra viện`).\n"
    "- Bỏ qua hoàn toàn tên người nhắn Discord, ngày giờ, tiêu đề, lời chào, hoặc bình luận ngoài lề.\n"
    "- Không thêm số thứ tự, không thêm tiêu đề mở đầu hay câu kết luận."
)


def contains_url(text: str) -> bool:
    """Return True if ``text`` contains an http(s) URL."""
    return bool(_URL_PATTERN.search(text))


def extract_urls(text: str) -> list[str]:
    """Return all http(s) URLs found in ``text``."""
    return _URL_PATTERN.findall(text)


@dataclass(frozen=True)
class ImageInput:
    """Base64-encoded image payload for Gemini multimodal interactions."""

    data_base64: str
    mime_type: str
    block_type: str = "image"

    @classmethod
    def from_bytes(cls, raw_bytes: bytes, mime_type: str) -> "ImageInput":
        """Encode raw image bytes to ASCII base64."""
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        return cls(data_base64=encoded, mime_type=mime_type, block_type="image")


@dataclass(frozen=True)
class DocumentInput:
    """Base64-encoded document payload (e.g. PDF) for Gemini interactions."""

    data_base64: str
    mime_type: str = "application/pdf"
    block_type: str = "document"

    @classmethod
    def from_bytes(cls, raw_bytes: bytes, mime_type: str = "application/pdf") -> "DocumentInput":
        """Encode raw document bytes to ASCII base64."""
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        return cls(data_base64=encoded, mime_type=mime_type, block_type="document")


@dataclass(frozen=True)
class AudioInput:
    """Base64-encoded audio payload (mp3, wav, ogg, ...) for Gemini interactions."""

    data_base64: str
    mime_type: str
    block_type: str = "audio"

    @classmethod
    def from_bytes(cls, raw_bytes: bytes, mime_type: str) -> "AudioInput":
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        return cls(data_base64=encoded, mime_type=mime_type, block_type="audio")


@dataclass(frozen=True)
class VideoInput:
    """Base64-encoded video payload (mp4, webm, mov, ...) for Gemini interactions."""

    data_base64: str
    mime_type: str
    block_type: str = "video"

    @classmethod
    def from_bytes(cls, raw_bytes: bytes, mime_type: str) -> "VideoInput":
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        return cls(data_base64=encoded, mime_type=mime_type, block_type="video")


MediaInput = ImageInput | DocumentInput | AudioInput | VideoInput


class GeminiNotConfiguredError(RuntimeError):
    """Raised when Gemini AI is invoked without a configured GEMINI_API_KEY."""


def _parse_model_list(*values: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize one or more model strings/sequences into a deduplicated tuple."""
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value is None:
            continue
        raw_items = [value] if isinstance(value, str) else list(value)
        for raw in raw_items:
            if not raw:
                continue
            for part in str(raw).split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    result.append(cleaned)
    return tuple(result)


def _thinking_level_for_model(
    model_name: str,
    configured: str | None,
    *,
    is_fallback: bool = False,
) -> str | None:
    """Resolve a valid thinking_level for a specific Gemini/Gemma model."""
    lowered = model_name.lower()
    if lowered.startswith("gemma-"):
        return None
    if lowered.startswith("gemini-2.5-flash-lite"):
        if is_fallback:
            return None
        return "low" if configured == "minimal" else configured

    supports_minimal = (
        ("flash-lite" in lowered and not lowered.startswith("gemini-2.5"))
        or lowered.startswith("gemini-3.6-flash")
        or lowered.startswith("gemini-3-flash-preview")
    )

    if is_fallback:
        return "minimal" if supports_minimal else "low"

    if configured == "minimal" and not supports_minimal:
        return "low"
    return configured


class GeminiChatService:
    """Manages stateful multi-turn conversations with Gemini via Interactions API."""

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-3.5-flash-lite",
        system_instruction: str = "",
        thinking_level: str | None = "low",
        fallback_model: str | None = "gemini-3.1-flash-lite",
        fallback_models: Sequence[str] | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        primary_timeout: float | None = DEFAULT_PRIMARY_TIMEOUT_SECONDS,
        knowledge_provider: Callable[[], str] | None = None,
        command_provider: Callable[[], str] | None = None,
        skill_provider: Callable[[], str] | None = None,
        usage_tracker: GeminiUsageTracker | None = None,
        client: Any | None = None,
        openai_api_key: str | None = None,
        openai_exam_model: str = "gpt-6-luna",
        openai_exam_fallback_model: str | None = "gpt-5.4-mini",
        openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
        openai_exam_timeout: float = DEFAULT_OPENAI_EXAM_TIMEOUT_SECONDS,
    ) -> None:
        self.model = model
        self.system_instruction = system_instruction
        self.thinking_level = thinking_level
        parsed_fallbacks = _parse_model_list(
            fallback_models if fallback_models is not None else fallback_model
        )
        self.fallback_models: tuple[str, ...] = tuple(
            name for name in parsed_fallbacks if name != model
        )
        self.fallback_model: str | None = (
            self.fallback_models[0] if self.fallback_models else None
        )
        self.request_timeout = request_timeout
        self.primary_timeout = primary_timeout
        self.knowledge_provider = knowledge_provider
        self.command_provider = command_provider
        self.skill_provider = skill_provider
        self.usage_tracker = usage_tracker or GeminiUsageTracker(primary_model=model)
        self._sessions: dict[str, str] = {}
        self.openai_api_key = openai_api_key.strip() if openai_api_key else None
        self.openai_exam_models: tuple[str, ...] = _parse_model_list(
            openai_exam_model, openai_exam_fallback_model
        )
        self.openai_base_url = (openai_base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
        self.openai_exam_timeout = openai_exam_timeout

        if client is not None:
            self._client = client
        elif api_key:
            self._client = genai.Client(api_key=api_key)
        else:
            self._client = None

    @property
    def is_configured(self) -> bool:
        """Return True if a Gemini client is available."""
        return self._client is not None

    @property
    def openai_exam_enabled(self) -> bool:
        """Return True when OpenAI API is configured for `/thithu` & `/chamdiem`."""
        return bool(self.openai_api_key and self.openai_exam_models)

    def _effective_system_instruction(self) -> str:
        """Combine base instruction, knowledge, official/custom commands, and highest-priority skills last."""
        parts = [part.strip() for part in (self.system_instruction,) if part and part.strip()]
        if self.knowledge_provider is not None:
            extra = self.knowledge_provider().strip()
            if extra:
                parts.append(extra)
        if self.command_provider is not None:
            cmds = self.command_provider().strip()
            if cmds:
                parts.append(cmds)
        if self.skill_provider is not None:
            skills = self.skill_provider().strip()
            if skills:
                parts.append(skills)
        return "\n\n".join(parts)

    def _build_input_payload(
        self,
        cleaned_prompt: str,
        images: Sequence[MediaInput] | None = None,
    ) -> str | list[dict[str, str]]:
        """Build either plain text or multimodal list input for Gemini."""
        if not images:
            return cleaned_prompt

        block_types = {item.block_type for item in images}
        if "document" in block_types:
            default_prompt = DEFAULT_DOCUMENT_PROMPT
        elif "video" in block_types:
            default_prompt = DEFAULT_VIDEO_PROMPT
        elif "audio" in block_types:
            default_prompt = DEFAULT_AUDIO_PROMPT
        else:
            default_prompt = DEFAULT_IMAGE_PROMPT
        prompt_text = cleaned_prompt or default_prompt
        blocks: list[dict[str, str]] = [{"type": "text", "text": prompt_text}]
        for item in images:
            blocks.append(
                {
                    "type": item.block_type,
                    "data": item.data_base64,
                    "mime_type": item.mime_type,
                }
            )
        return blocks

    def _build_request_kwargs(
        self,
        session_key: str,
        cleaned_prompt: str,
        *,
        model: str,
        thinking_level: str | None,
        images: Sequence[MediaInput] | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Build keyword arguments for `aio.interactions.create`."""
        kwargs: dict[str, Any] = {
            "model": model,
            "input": self._build_input_payload(cleaned_prompt, images=images),
            "timeout": self.request_timeout,
        }
        full_instruction = self._effective_system_instruction()
        if full_instruction:
            kwargs["system_instruction"] = full_instruction
        if thinking_level:
            kwargs["generation_config"] = {"thinking_level": thinking_level}
        if _URL_PATTERN.search(cleaned_prompt):
            kwargs["tools"] = [{"type": "url_context"}]

        previous_id = self._sessions.get(session_key)
        if previous_id:
            kwargs["previous_interaction_id"] = previous_id

        if stream:
            kwargs["stream"] = True

        return kwargs

    def _ensure_configured(self) -> Any:
        if self._client is None:
            raise GeminiNotConfiguredError(
                "GEMINI_API_KEY chưa được cấu hình. Hãy thêm key vào biến môi trường hoặc file .env."
            )
        return self._client

    def _model_candidates(self) -> list[tuple[str, str | None]]:
        """Return ordered primary + fallback `(model, thinking_level)` pairs (respecting cooldown)."""
        primary_thinking = _thinking_level_for_model(
            self.model, self.thinking_level, is_fallback=False
        )
        primary_pair: tuple[str, str | None] = (self.model, primary_thinking)
        fallback_pairs: list[tuple[str, str | None]] = []
        for fb_model in self.fallback_models:
            if fb_model == self.model:
                continue
            fb_thinking = _thinking_level_for_model(
                fb_model, self.thinking_level, is_fallback=True
            )
            fallback_pairs.append((fb_model, fb_thinking))

        if fallback_pairs and self.usage_tracker.is_primary_cooling_down():
            return [*fallback_pairs, primary_pair]
        return [primary_pair, *fallback_pairs]

    def _timeout_for_attempt(self, idx: int, total_candidates: int) -> float:
        """Use shorter timeout on primary model when fallback models are available."""
        if idx == 0 and total_candidates > 1 and self.primary_timeout and self.primary_timeout > 0:
            return min(self.primary_timeout, self.request_timeout)
        return self.request_timeout

    async def ask(
        self,
        session_key: str,
        prompt: str,
        images: Sequence[MediaInput] | None = None,
    ) -> str:
        """Send a prompt (optionally with images/documents) to Gemini and save state."""
        client = self._ensure_configured()

        cleaned_prompt = prompt.strip()
        if not cleaned_prompt and not images:
            return "Bạn hãy nhập nội dung câu hỏi để mình trả lời nhé."

        candidates = self._model_candidates()
        for idx, (model_name, thinking) in enumerate(candidates):
            attempt_timeout = self._timeout_for_attempt(idx, len(candidates))
            kwargs = self._build_request_kwargs(
                session_key,
                cleaned_prompt,
                model=model_name,
                thinking_level=thinking,
                images=images,
                stream=False,
            )
            kwargs["timeout"] = attempt_timeout
            attempt_start = time.perf_counter()
            try:
                async with asyncio.timeout(attempt_timeout):
                    interaction = await client.aio.interactions.create(**kwargs)
                latency_ms = (time.perf_counter() - attempt_start) * 1000.0
                self.usage_tracker.record_success(
                    model_name,
                    latency_ms=latency_ms,
                    tokens=extract_usage_tokens(interaction),
                )
                interaction_id = getattr(interaction, "id", None)
                if interaction_id:
                    self._sessions[session_key] = interaction_id
                output_text = (getattr(interaction, "output_text", None) or "").strip()
                return output_text or "(Mình không nhận được nội dung phản hồi từ mô hình.)"
            except Exception as exc:
                next_model = candidates[idx + 1][0] if idx + 1 < len(candidates) else None
                self.usage_tracker.record_error(
                    model_name,
                    is_rate_limit=is_rate_limit_error(exc),
                    fallback_model=next_model,
                )
                if idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Model %s failed (%s); falling back to %s",
                    model_name,
                    exc,
                    next_model,
                )

        raise RuntimeError("No Gemini model candidates available.")

    async def stream_ask(
        self,
        session_key: str,
        prompt: str,
        images: Sequence[MediaInput] | None = None,
    ) -> AsyncIterator[str]:
        """Stream text deltas from Gemini (optionally with images/documents) with fallback."""
        client = self._ensure_configured()

        cleaned_prompt = prompt.strip()
        if not cleaned_prompt and not images:
            yield "Bạn hãy nhập nội dung câu hỏi để mình trả lời nhé."
            return

        candidates = self._model_candidates()
        for idx, (model_name, thinking) in enumerate(candidates):
            emitted_any = False
            stream_tokens = 0
            first_token_timeout = self._timeout_for_attempt(idx, len(candidates))
            kwargs = self._build_request_kwargs(
                session_key,
                cleaned_prompt,
                model=model_name,
                thinking_level=thinking,
                images=images,
                stream=True,
            )
            attempt_start = time.perf_counter()
            try:
                loop = asyncio.get_running_loop()
                started_at = loop.time()
                async with asyncio.timeout(self.request_timeout):
                    stream = await asyncio.wait_for(
                        client.aio.interactions.create(**kwargs),
                        timeout=first_token_timeout,
                    )
                    aiter = stream.__aiter__()
                    while True:
                        if not emitted_any:
                            remaining_first = first_token_timeout - (loop.time() - started_at)
                            if remaining_first <= 0:
                                raise TimeoutError(
                                    f"Model {model_name} timed out before first token"
                                )
                            try:
                                event = await asyncio.wait_for(
                                    aiter.__anext__(),
                                    timeout=remaining_first,
                                )
                            except StopAsyncIteration:
                                break
                        else:
                            try:
                                event = await aiter.__anext__()
                            except StopAsyncIteration:
                                break

                        event_type = getattr(event, "event_type", None)

                        if event_type in ("interaction.created", "interaction.completed"):
                            interaction = getattr(event, "interaction", None)
                            interaction_id = getattr(interaction, "id", None)
                            if interaction_id:
                                self._sessions[session_key] = interaction_id
                            if event_type == "interaction.completed":
                                extracted = extract_usage_tokens(interaction) or extract_usage_tokens(event)
                                if extracted > 0:
                                    stream_tokens = extracted
                        elif event_type == "step.delta":
                            delta = getattr(event, "delta", None)
                            if getattr(delta, "type", None) == "text":
                                text_chunk = getattr(delta, "text", "")
                                if text_chunk:
                                    emitted_any = True
                                    yield text_chunk
                        elif event_type == "error":
                            error_obj = getattr(event, "error", None)
                            raise RuntimeError(f"Gemini streaming error: {error_obj}")

                latency_ms = (time.perf_counter() - attempt_start) * 1000.0
                self.usage_tracker.record_success(
                    model_name,
                    latency_ms=latency_ms,
                    tokens=stream_tokens,
                )
                return
            except Exception as exc:
                next_model = candidates[idx + 1][0] if idx + 1 < len(candidates) else None
                self.usage_tracker.record_error(
                    model_name,
                    is_rate_limit=is_rate_limit_error(exc),
                    fallback_model=next_model,
                )
                if emitted_any or idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Streaming model %s failed (%s); falling back to %s",
                    model_name,
                    exc,
                    next_model,
                )

    async def summarize_knowledge_source(
        self,
        raw_input: str,
        media: Sequence[MediaInput] | None = None,
        *,
        system_instruction: str = URL_KNOWLEDGE_SYSTEM_INSTRUCTION,
    ) -> str:
        """Extract a compact knowledge or skill summary from URLs, PDFs, images, or text files."""
        client = self._ensure_configured()
        cleaned = raw_input.strip()
        if not cleaned and not media:
            raise ValueError("Nguồn kiến thức không được để trống.")

        prompt_for_model = (
            cleaned
            or "Hãy đọc toàn bộ tài liệu/hình ảnh đính kèm và trích xuất các nội dung quan trọng."
        )
        input_payload = self._build_input_payload(prompt_for_model, images=media)
        has_url = contains_url(cleaned)

        candidates = self._model_candidates()
        for idx, (model_name, thinking) in enumerate(candidates):
            attempt_timeout = self._timeout_for_attempt(idx, len(candidates))
            kwargs: dict[str, Any] = {
                "model": model_name,
                "input": input_payload,
                "system_instruction": system_instruction,
                "store": False,
                "timeout": attempt_timeout,
            }
            if has_url:
                kwargs["tools"] = [{"type": "url_context"}]
            if thinking:
                kwargs["generation_config"] = {"thinking_level": thinking}

            attempt_start = time.perf_counter()
            try:
                async with asyncio.timeout(attempt_timeout):
                    interaction = await client.aio.interactions.create(**kwargs)
                latency_ms = (time.perf_counter() - attempt_start) * 1000.0
                self.usage_tracker.record_success(
                    model_name,
                    latency_ms=latency_ms,
                    tokens=extract_usage_tokens(interaction),
                )
                output_text = (getattr(interaction, "output_text", None) or "").strip()
                if output_text:
                    return output_text
                raise RuntimeError("Empty summary returned from Gemini extraction")
            except Exception as exc:
                next_model = candidates[idx + 1][0] if idx + 1 < len(candidates) else None
                self.usage_tracker.record_error(
                    model_name,
                    is_rate_limit=is_rate_limit_error(exc),
                    fallback_model=next_model,
                )
                if idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Extraction failed on %s (%s); falling back to %s",
                    model_name,
                    exc,
                    next_model,
                )

        raise RuntimeError("No Gemini model candidates available.")

    async def summarize_skill_source(
        self,
        raw_input: str,
        media: Sequence[MediaInput] | None = None,
    ) -> str:
        """Distill a behavioral skill/rule from text, URLs, or files into a compact instruction."""
        return await self.summarize_knowledge_source(
            raw_input,
            media=media,
            system_instruction=SKILL_EXTRACTION_SYSTEM_INSTRUCTION,
        )

    async def extract_commands_from_source(
        self,
        raw_input: str,
        media: Sequence[MediaInput] | None = None,
    ) -> str:
        """Extract `/command : meaning` lines from screenshots, documents, or free-form text."""
        return await self.summarize_knowledge_source(
            raw_input,
            media=media,
            system_instruction=COMMAND_EXTRACTION_SYSTEM_INSTRUCTION,
        )

    async def summarize_url_knowledge(self, raw_input: str) -> str:
        """Read URL(s) in ``raw_input`` via url_context and return a compact knowledge summary."""
        return await self.summarize_knowledge_source(raw_input)

    async def generate_stateless(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        include_knowledge: bool = False,
        include_skills: bool = False,
    ) -> str:
        """Run a one-shot stateless Gemini request (with fallback & usage tracking)."""
        client = self._ensure_configured()
        parts: list[str] = []
        if system_instruction.strip():
            parts.append(system_instruction.strip())
        if include_knowledge and self.knowledge_provider is not None:
            kb = self.knowledge_provider().strip()
            if kb:
                parts.append(kb)
        if include_skills and self.skill_provider is not None:
            sk = self.skill_provider().strip()
            if sk:
                parts.append(sk)
        full_instruction = "\n\n".join(parts)

        candidates = self._model_candidates()
        for idx, (model_name, thinking) in enumerate(candidates):
            attempt_timeout = self._timeout_for_attempt(idx, len(candidates))
            kwargs: dict[str, Any] = {
                "model": model_name,
                "input": prompt,
                "store": False,
                "timeout": attempt_timeout,
            }
            if full_instruction:
                kwargs["system_instruction"] = full_instruction
            if thinking:
                kwargs["generation_config"] = {"thinking_level": thinking}

            attempt_start = time.perf_counter()
            try:
                async with asyncio.timeout(attempt_timeout):
                    interaction = await client.aio.interactions.create(**kwargs)
                latency_ms = (time.perf_counter() - attempt_start) * 1000.0
                self.usage_tracker.record_success(
                    model_name,
                    latency_ms=latency_ms,
                    tokens=extract_usage_tokens(interaction),
                )
                output_text = (getattr(interaction, "output_text", None) or "").strip()
                if output_text:
                    return output_text
                raise RuntimeError("Empty response from Gemini stateless generation")
            except Exception as exc:
                next_model = candidates[idx + 1][0] if idx + 1 < len(candidates) else None
                self.usage_tracker.record_error(
                    model_name,
                    is_rate_limit=is_rate_limit_error(exc),
                    fallback_model=next_model,
                )
                if idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Stateless model %s failed (%s); falling back to %s",
                    model_name,
                    exc,
                    next_model,
                )

        raise RuntimeError("No Gemini model candidates available.")

    async def _call_openai_chat_json(
        self,
        model_name: str,
        prompt: str,
        system_instruction: str,
    ) -> str:
        """Call OpenAI Chat Completions API for structured JSON exam generation/grading."""
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")

        messages: list[dict[str, str]] = []
        if system_instruction.strip():
            messages.append({"role": "system", "content": system_instruction.strip()})
        messages.append({"role": "user", "content": prompt})

        url = f"{self.openai_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json",
        }

        async def _post(use_json_format: bool) -> tuple[int, Any, str]:
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
            }
            if use_json_format:
                payload["response_format"] = {"type": "json_object"}
            timeout = aiohttp.ClientTimeout(total=self.openai_exam_timeout)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, headers=headers, json=payload) as resp:
                    raw_text = await resp.text()
                    try:
                        data = await resp.json(content_type=None)
                    except Exception:
                        data = None
                    return resp.status, data, raw_text

        status, data, raw_text = await _post(use_json_format=True)
        if status == 400 and "response_format" in raw_text.lower():
            status, data, raw_text = await _post(use_json_format=False)

        if status >= 400:
            err_msg = raw_text[:300]
            if isinstance(data, dict) and isinstance(data.get("error"), dict):
                err_msg = str(data["error"].get("message") or err_msg)
            raise RuntimeError(f"OpenAI HTTP {status} ({model_name}): {err_msg}")

        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices, list):
            raise RuntimeError(f"Empty choices returned from OpenAI model {model_name}")
        message_obj = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message_obj.get("content") if isinstance(message_obj, dict) else None
        if isinstance(content, list):
            text_parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("text")
            ]
            output_text = "\n".join(text_parts).strip()
        else:
            output_text = str(content or "").strip()

        if not output_text:
            raise RuntimeError(f"Empty response content from OpenAI model {model_name}")
        return output_text

    async def generate_exam_json(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        include_knowledge: bool = False,
        include_skills: bool = True,
    ) -> str:
        """Hybrid exam generation/grading: OpenAI (`gpt-6-luna` -> `gpt-5.4-mini`) with automatic Gemini fallback.

        Used exclusively by `/thithu` and `/chamdiem` where prompts are compact (~4K–6K tokens).
        Everyday AI chat remains 100% on Gemini API.
        """
        if self.openai_exam_enabled:
            parts: list[str] = []
            if system_instruction.strip():
                parts.append(system_instruction.strip())
            if include_knowledge and self.knowledge_provider is not None:
                kb = self.knowledge_provider().strip()
                if kb:
                    parts.append(kb)
            if include_skills and self.skill_provider is not None:
                sk = self.skill_provider().strip()
                if sk:
                    parts.append(sk)
            full_instruction = "\n\n".join(parts)

            last_exc: Exception | None = None
            for idx, model_name in enumerate(self.openai_exam_models):
                try:
                    return await self._call_openai_chat_json(model_name, prompt, full_instruction)
                except Exception as exc:
                    last_exc = exc
                    next_target = (
                        self.openai_exam_models[idx + 1]
                        if idx + 1 < len(self.openai_exam_models)
                        else ("Gemini fallback" if self.is_configured else "none")
                    )
                    logger.warning(
                        "OpenAI exam model %s failed (%s); falling back to %s",
                        model_name,
                        exc,
                        next_target,
                    )

            if not self.is_configured:
                assert last_exc is not None
                raise last_exc

        return await self.generate_stateless(
            prompt,
            system_instruction=system_instruction,
            include_knowledge=include_knowledge,
            include_skills=include_skills,
        )

    def reset_session(self, session_key: str) -> bool:
        """Clear saved conversation state for the given session key."""
        return self._sessions.pop(session_key, None) is not None

    def reset_all_sessions(self) -> int:
        """Clear all saved conversation states so updated skills/knowledge take effect immediately."""
        count = len(self._sessions)
        self._sessions.clear()
        return count

    def active_session_count(self) -> int:
        """Return the number of active conversation sessions in memory."""
        return len(self._sessions)
