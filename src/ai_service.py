"""Gemini AI chat service using the current google-genai Interactions API."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from google import genai


logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_IMAGE_PROMPT = "Hãy xem và mô tả chi tiết hình ảnh này."
DEFAULT_DOCUMENT_PROMPT = "Hãy đọc và tóm tắt nội dung tài liệu này."
_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)

URL_KNOWLEDGE_SYSTEM_INSTRUCTION = (
    "Bạn là công cụ trích xuất kiến thức cho bot Discord. "
    "Hãy đọc kỹ toàn bộ nguồn người dùng cung cấp (link web, file PDF, hình ảnh hoặc file văn bản) "
    "và cô đọng lại thành các gạch đầu dòng ngắn gọn, rõ ràng bằng tiếng Việt để lưu vào bộ nhớ dài hạn. "
    "Giữ chính xác mọi quy định, con số, mức phạt, lệnh, điều kiện và thông tin quan trọng; "
    "bỏ qua menu, quảng cáo và câu chữ rườm rà. Cố gắng giữ bản tóm tắt súc tích (dưới 1500 ký tự nếu có thể)."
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


MediaInput = ImageInput | DocumentInput


class GeminiNotConfiguredError(RuntimeError):
    """Raised when Gemini AI is invoked without a configured GEMINI_API_KEY."""


class GeminiChatService:
    """Manages stateful multi-turn conversations with Gemini via Interactions API."""

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-3.5-flash-lite",
        system_instruction: str = "",
        thinking_level: str | None = "high",
        fallback_model: str | None = "gemini-3.5-flash-lite",
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        knowledge_provider: Callable[[], str] | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.system_instruction = system_instruction
        self.thinking_level = thinking_level
        self.fallback_model = fallback_model
        self.request_timeout = request_timeout
        self.knowledge_provider = knowledge_provider
        self._sessions: dict[str, str] = {}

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

    def _effective_system_instruction(self) -> str:
        """Combine base system instruction with any dynamic learned knowledge."""
        parts = [part.strip() for part in (self.system_instruction,) if part and part.strip()]
        if self.knowledge_provider is not None:
            extra = self.knowledge_provider().strip()
            if extra:
                parts.append(extra)
        return "\n\n".join(parts)

    def _build_input_payload(
        self,
        cleaned_prompt: str,
        images: Sequence[MediaInput] | None = None,
    ) -> str | list[dict[str, str]]:
        """Build either plain text or multimodal list input for Gemini."""
        if not images:
            return cleaned_prompt

        has_document = any(item.block_type == "document" for item in images)
        default_prompt = DEFAULT_DOCUMENT_PROMPT if has_document else DEFAULT_IMAGE_PROMPT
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
        """Return primary and optional fallback `(model, thinking_level)` pairs."""
        primary_thinking = self.thinking_level
        if primary_thinking == "minimal" and (
            self.model.startswith("gemini-4") or self.model == "gemini-helium"
        ):
            primary_thinking = "low"
        candidates: list[tuple[str, str | None]] = [(self.model, primary_thinking)]
        if self.fallback_model and self.fallback_model != self.model:
            fallback_thinking = "minimal" if "flash-lite" in self.fallback_model else "low"
            candidates.append((self.fallback_model, fallback_thinking))
        return candidates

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
            kwargs = self._build_request_kwargs(
                session_key,
                cleaned_prompt,
                model=model_name,
                thinking_level=thinking,
                images=images,
                stream=False,
            )
            try:
                async with asyncio.timeout(self.request_timeout):
                    interaction = await client.aio.interactions.create(**kwargs)
                interaction_id = getattr(interaction, "id", None)
                if interaction_id:
                    self._sessions[session_key] = interaction_id
                output_text = (getattr(interaction, "output_text", None) or "").strip()
                return output_text or "(Mình không nhận được nội dung phản hồi từ mô hình.)"
            except Exception as exc:
                if idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Primary model %s failed (%s); falling back to %s",
                    model_name,
                    exc,
                    candidates[idx + 1][0],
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
            kwargs = self._build_request_kwargs(
                session_key,
                cleaned_prompt,
                model=model_name,
                thinking_level=thinking,
                images=images,
                stream=True,
            )
            try:
                async with asyncio.timeout(self.request_timeout):
                    stream = await client.aio.interactions.create(**kwargs)
                    async for event in stream:
                        event_type = getattr(event, "event_type", None)

                        if event_type in ("interaction.created", "interaction.completed"):
                            interaction = getattr(event, "interaction", None)
                            interaction_id = getattr(interaction, "id", None)
                            if interaction_id:
                                self._sessions[session_key] = interaction_id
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
                return
            except Exception as exc:
                if emitted_any or idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Primary streaming model %s failed (%s); falling back to %s",
                    model_name,
                    exc,
                    candidates[idx + 1][0],
                )

    async def summarize_knowledge_source(
        self,
        raw_input: str,
        media: Sequence[MediaInput] | None = None,
    ) -> str:
        """Extract a compact knowledge summary from URLs, PDFs, images, or text files."""
        client = self._ensure_configured()
        cleaned = raw_input.strip()
        if not cleaned and not media:
            raise ValueError("Nguồn kiến thức không được để trống.")

        prompt_for_model = (
            cleaned
            or "Hãy đọc toàn bộ tài liệu/hình ảnh đính kèm và trích xuất các kiến thức quan trọng."
        )
        input_payload = self._build_input_payload(prompt_for_model, images=media)
        has_url = contains_url(cleaned)

        candidates = self._model_candidates()
        for idx, (model_name, thinking) in enumerate(candidates):
            kwargs: dict[str, Any] = {
                "model": model_name,
                "input": input_payload,
                "system_instruction": URL_KNOWLEDGE_SYSTEM_INSTRUCTION,
                "store": False,
                "timeout": self.request_timeout,
            }
            if has_url:
                kwargs["tools"] = [{"type": "url_context"}]
            if thinking:
                kwargs["generation_config"] = {"thinking_level": thinking}

            try:
                async with asyncio.timeout(self.request_timeout):
                    interaction = await client.aio.interactions.create(**kwargs)
                output_text = (getattr(interaction, "output_text", None) or "").strip()
                if output_text:
                    return output_text
                raise RuntimeError("Empty summary returned from Gemini knowledge extraction")
            except Exception as exc:
                if idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Knowledge extraction failed on %s (%s); falling back to %s",
                    model_name,
                    exc,
                    candidates[idx + 1][0],
                )

        raise RuntimeError("No Gemini model candidates available.")

    async def summarize_url_knowledge(self, raw_input: str) -> str:
        """Read URL(s) in ``raw_input`` via url_context and return a compact knowledge summary."""
        return await self.summarize_knowledge_source(raw_input)

    def reset_session(self, session_key: str) -> bool:
        """Clear saved conversation state for the given session key."""
        return self._sessions.pop(session_key, None) is not None

    def active_session_count(self) -> int:
        """Return the number of active conversation sessions in memory."""
        return len(self._sessions)
