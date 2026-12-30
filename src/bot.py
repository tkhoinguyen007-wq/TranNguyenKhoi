"""Discord bot implementation with slash commands, multimodal AI, and role/DM knowledge updates."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import discord
from discord import app_commands
from discord.ext import commands

from src.ai_service import (
    AudioInput,
    DocumentInput,
    GeminiChatService,
    GeminiNotConfiguredError,
    ImageInput,
    MediaInput,
    VideoInput,
    contains_url,
    extract_urls,
)
from src.api_metrics import GeminiUsageTracker, build_api_status_embed, ping_active_model
from src.config import BotConfig
from src.file_extract import (
    UnsupportedDocumentError,
    extract_document_text,
    is_legacy_office_document,
    is_office_document,
)
from src.event_views import (
    MISSION_STATUS_LABELS,
    DynamicEventButton,
    EventPanelView,
    MissionDecisionView,
    MissionInspectView,
    ReviewMissionView,
    _fetch_text_channel,
    _sync_proof_log_messages,
    _update_log_message,
)
from src.exam_grader import (
    MAX_SCAN_MESSAGES_DEFAULT,
    format_channel_grading_embeds,
    grade_channel_conversation,
)
from src.exam_manager import (
    CloseExamChannelView,
    ExamIngameNameModal,
    ExamManager,
    ExamPanelView,
    format_exam_panel_text,
)
from src.events import (
    EventStore,
    format_event_announcement,
    format_log_card,
    format_points,
    is_rename_approval,
    is_resign_approval,
    is_valid_ingame_name,
    parse_rename_application,
    parse_resign_application,
    parse_staff_roster_names,
)
from src.knowledge import (
    GameCommandStore,
    KnowledgeStore,
    SkillStore,
    normalize_knowledge_scope,
    parse_command_lines,
)
from src.samp_rules import GTA_AE_COMMANDS, GtaAeCommand
from src.ticket_manager import (
    TicketManager,
    TicketPanelView,
    TicketRoomControlView,
    format_ticket_menu_text,
)
from src.utils import split_message


logger = logging.getLogger(__name__)

STREAM_EDIT_INTERVAL_SECONDS = 1.5
STREAM_TYPING_INDICATOR = " ..."
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB per image/PDF
MAX_OFFICE_FILE_BYTES = 15 * 1024 * 1024  # 15 MB per Word/Excel/PowerPoint file
MAX_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB per audio file
MAX_VIDEO_BYTES = 20 * 1024 * 1024  # 20 MB per video file
MAX_TEXT_FILE_BYTES = 1024 * 1024  # 1 MB per text/code file
MAX_TEXT_FILE_CHARS = 60_000
MAX_IMAGES_PER_MESSAGE = 6

TEXT_FILE_EXTENSIONS = (
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".kt",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cs",
    ".go",
    ".rs",
    ".php",
    ".rb",
    ".lua",
    ".pwn",
    ".inc",
    ".sh",
    ".bat",
    ".ps1",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".yaml",
    ".yml",
    ".toml",
    ".log",
    ".xml",
    ".sql",
    ".ini",
    ".cfg",
    ".conf",
    ".env.example",
    ".srt",
    ".vtt",
    ".tex",
)

AUDIO_EXTENSION_TO_MIME = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/aac",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".aiff": "audio/aiff",
}

VIDEO_EXTENSION_TO_MIME = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".3gp": "video/3gpp",
    ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv",
}


def resolve_audio_mime_type(content_type: str | None, filename: str | None) -> str | None:
    """Return a Gemini-friendly audio MIME type, or None if not audio."""
    if filename:
        lower_name = filename.lower()
        for ext, mime in AUDIO_EXTENSION_TO_MIME.items():
            if lower_name.endswith(ext):
                return mime
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type.startswith("audio/"):
            return {"audio/mpeg": "audio/mp3", "audio/x-wav": "audio/wav"}.get(base_type, base_type)
    return None


def resolve_video_mime_type(content_type: str | None, filename: str | None) -> str | None:
    """Return a Gemini-friendly video MIME type, or None if not video."""
    if filename:
        lower_name = filename.lower()
        for ext, mime in VIDEO_EXTENSION_TO_MIME.items():
            if lower_name.endswith(ext):
                return mime
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type.startswith("video/"):
            return base_type
    return None

SUPPORTED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
}

EXTENSION_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

_DM_ADD_RE = re.compile(r"^(?:!teach|dạy:|nhớ:|cập nhật:)\s*(.*)$", re.IGNORECASE | re.DOTALL)
_DM_LIST_RE = re.compile(r"^(?:!knowledge|xem kiến thức|kiến thức)$", re.IGNORECASE)
_DM_REMOVE_RE = re.compile(r"^(?:!forget|quên:|xóa kiến thức)\s*(.*)$", re.IGNORECASE)


@asynccontextmanager
async def _safe_typing(channel: Any) -> AsyncIterator[None]:
    """Trigger Discord typing indicator without letting transient 429/HTTP errors abort replies."""
    typing_cm = channel.typing()
    entered = False
    try:
        await typing_cm.__aenter__()
        entered = True
    except (discord.HTTPException, OSError):
        logger.warning("Skipping typing indicator due to Discord HTTP/network error")
    try:
        yield
    finally:
        if entered:
            try:
                await typing_cm.__aexit__(None, None, None)
            except (discord.HTTPException, OSError):
                pass


def make_session_key(channel_id: int, user_id: int) -> str:
    """Build a per-channel, per-user session key for stateful AI chat."""
    return f"{channel_id}:{user_id}"


def should_handle_ai_message(
    *,
    channel_id: int,
    is_dm: bool,
    is_mentioned: bool,
    ai_chat_channel_id: int | None = None,
    ai_chat_channel_ids: Sequence[int] | None = None,
) -> bool:
    """Return True when a message should trigger an AI reply."""
    if is_dm:
        return True
    allowed_ids: set[int] = set(ai_chat_channel_ids or ())
    if ai_chat_channel_id is not None:
        allowed_ids.add(ai_chat_channel_id)
    if allowed_ids:
        return channel_id in allowed_ids
    return is_mentioned


def strip_bot_mention(content: str, bot_user_id: int) -> str:
    """Remove direct bot mention tags from a Discord message."""
    pattern = rf"<@!?{bot_user_id}>"
    return re.sub(pattern, "", content).strip()


def resolve_image_mime_type(content_type: str | None, filename: str | None) -> str | None:
    """Normalize and validate an attachment's image MIME type."""
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type == "image/jpg":
            base_type = "image/jpeg"
        if base_type in SUPPORTED_IMAGE_MIME_TYPES:
            return base_type

    if filename:
        lower_name = filename.lower()
        for ext, mime in EXTENSION_TO_MIME.items():
            if lower_name.endswith(ext):
                return mime

    return None


def is_pdf_attachment(content_type: str | None, filename: str | None) -> bool:
    """Return True if an attachment is a PDF document."""
    if content_type and content_type.split(";", 1)[0].strip().lower() == "application/pdf":
        return True
    return bool(filename and filename.lower().endswith(".pdf"))


def is_text_attachment(content_type: str | None, filename: str | None) -> bool:
    """Return True if an attachment is a supported plain-text/code/data file."""
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type.startswith("text/") or base_type in ("application/json", "application/xml"):
            return True
    return bool(filename and filename.lower().endswith(TEXT_FILE_EXTENSIONS))


def is_named_knowledge_owner(user: Any, config: BotConfig) -> bool:
    """Return True if ``user`` matches an explicit owner username (e.g. _ngkhoi.9999)."""
    username = (getattr(user, "name", "") or "").strip().lower()
    allowed_usernames = {name.strip().lower() for name in config.manager_usernames if name.strip()}
    return bool(username and username in allowed_usernames)


def is_knowledge_manager(user: Any, config: BotConfig) -> bool:
    """Return True if ``user`` is an authorized username or holds the manager role."""
    if is_named_knowledge_owner(user, config):
        return True

    target_role = config.manager_role_name.strip().lower()
    roles = getattr(user, "roles", None) or ()
    return any((getattr(role, "name", "") or "").strip().lower() == target_role for role in roles)


def is_trusted_knowledge_bot(user: Any, config: BotConfig) -> bool:
    """Return True if ``user`` is a bot explicitly allowed to feed knowledge."""
    if not getattr(user, "bot", False):
        return False

    allowed = {entry.strip().lower() for entry in config.trusted_knowledge_bots if entry.strip()}
    if not allowed:
        return False

    user_id = str(getattr(user, "id", "") or "").strip().lower()
    name = (getattr(user, "name", "") or "").strip().lower()
    discriminator = (getattr(user, "discriminator", "") or "").strip().lower()
    full_tag = f"{name}#{discriminator}" if discriminator and discriminator != "0" else name

    return user_id in allowed or full_tag in allowed or name in allowed


def extract_message_knowledge_text(message: Any) -> str:
    """Extract plain text and embed content from a message for knowledge ingestion."""
    parts: list[str] = []
    content = (getattr(message, "content", None) or "").strip()
    if content:
        parts.append(content)

    for embed in getattr(message, "embeds", None) or ():
        title = (getattr(embed, "title", None) or "").strip()
        description = (getattr(embed, "description", None) or "").strip()
        if title:
            parts.append(title)
        if description:
            parts.append(description)
        for field in getattr(embed, "fields", None) or ():
            fname = (getattr(field, "name", None) or "").strip()
            fval = (getattr(field, "value", None) or "").strip()
            if fname and fval:
                parts.append(f"{fname}: {fval}")
            elif fval:
                parts.append(fval)

    return "\n".join(parts).strip()


def classify_staff_help_report(content: str) -> tuple[str | None, str]:
    """Classify nightly STAFF BOT help reports into stable upsert keys.

    Returns ``(key, formatted_content)``. When ``key`` is non-None, newer nightly
    reports overwrite the previous day's table instead of stacking stale copies.
    """
    cleaned = content.strip()
    if not cleaned:
        return (None, "")

    lowered = cleaned.lower()
    has_cumulative = any(
        token in lowered
        for token in (
            "tích lũy",
            "tích luỹ",
            "tich luy",
            "tổng số help",
            "tổng help",
            "tất cả",
            "all time",
            "toàn thời gian",
        )
    )
    has_monthly = any(
        token in lowered
        for token in (
            "tổng kết hỗ trợ",
            "update hỗ trợ",
            "help tháng",
            "trong tháng",
            "hỗ trợ tháng",
        )
    )
    has_generic_help = any(token in lowered for token in ("số liệu help", "bảng help"))
    has_staff_table = any(
        marker in lowered for marker in ("<helper", "< helper", "<support", "< support", "<advisors", "< advisors")
    )

    if has_cumulative and has_monthly:
        return (
            "staff_help_combined",
            f"[SỐ LIỆU HELP TRONG THÁNG & HELP TÍCH LŨY MỚI NHẤT]\n{cleaned}",
        )
    if has_cumulative:
        return (
            "staff_help_cumulative",
            f"[SỐ LIỆU HELP TÍCH LŨY MỚI NHẤT (từ khi tham gia đến hiện tại)]\n{cleaned}",
        )
    if has_monthly or has_generic_help or (has_staff_table and ("help" in lowered or "hỗ trợ" in lowered)):
        return (
            "staff_help_monthly",
            f"[SỐ LIỆU HELP TRONG THÁNG MỚI NHẤT]\n{cleaned}",
        )

    return (None, cleaned)


def parse_dm_knowledge_command(text: str) -> tuple[str, str] | None:
    """Parse DM live-update knowledge commands; return None for regular AI chat."""
    cleaned = text.strip()
    if not cleaned:
        return None

    if _DM_LIST_RE.match(cleaned):
        return ("list", "")

    add_match = _DM_ADD_RE.match(cleaned)
    if add_match:
        return ("add", add_match.group(1).strip())

    remove_match = _DM_REMOVE_RE.match(cleaned)
    if remove_match:
        return ("remove", remove_match.group(1).strip())

    return None


def is_pdf_attachment(content_type: str | None, filename: str | None) -> bool:
    """Return True if an attachment is a PDF document."""
    if content_type and content_type.split(";", 1)[0].strip().lower() == "application/pdf":
        return True
    return bool(filename and filename.lower().endswith(".pdf"))


def is_text_attachment(content_type: str | None, filename: str | None) -> bool:
    """Return True if an attachment is a supported plain-text/code/data file."""
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type.startswith("text/") or base_type in ("application/json", "application/xml"):
            return True
    return bool(filename and filename.lower().endswith(TEXT_FILE_EXTENSIONS))


def format_countdown_seconds(remaining: int) -> str:
    """Format countdown display text in seconds."""
    if remaining <= 0:
        return "⏰ Hết giờ !"
    return f"⏳ Đếm ngược: **{remaining} giây**"


def countdown_step_interval(remaining: int) -> int:
    """Choose an edit interval in seconds that stays smooth without hitting Discord rate limits."""
    if remaining <= 10:
        return 1
    if remaining <= 60:
        return 2
    return 5


def format_uptime(started_at: datetime, now: datetime | None = None) -> str:
    """Format elapsed bot uptime as a readable string."""
    current = now or datetime.now(timezone.utc)
    total_seconds = max(0, int((current - started_at).total_seconds()))
    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)

    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or parts:
        parts.append(f"{hours}h")
    if minutes or parts:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    return " ".join(parts)


def build_stream_preview(text: str, *, finished: bool = False) -> str:
    """Build a safe <=2000-character preview of the first message while streaming."""
    chunks = split_message(text, max_length=1880)
    if not chunks:
        return "(Mình không nhận được nội dung phản hồi từ mô hình.)" if finished else "..."

    first_chunk = chunks[0]
    if finished:
        return first_chunk
    return f"{first_chunk}{STREAM_TYPING_INDICATOR}"


class DiscordGeminiBot(commands.Bot):
    """Discord bot combining utility slash commands, multimodal AI, and managed knowledge."""

    def __init__(
        self,
        config: BotConfig,
        ai_service: GeminiChatService | None = None,
        knowledge_store: KnowledgeStore | None = None,
        skill_store: SkillStore | None = None,
        command_store: GameCommandStore | None = None,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True

        super().__init__(command_prefix="!", intents=intents, help_command=None)
        self.config = config
        self.started_at = datetime.now(timezone.utc)
        self.knowledge_store = knowledge_store or KnowledgeStore(
            file_path=config.knowledge_file,
            gist_id=config.knowledge_gist_id,
            github_token=config.knowledge_github_token,
        )
        self.skill_store = skill_store or SkillStore(
            file_path=config.skill_file,
            gist_id=config.knowledge_gist_id,
            github_token=config.knowledge_github_token,
        )
        self.command_store = command_store or GameCommandStore(
            file_path=config.command_file,
            gist_id=config.knowledge_gist_id,
            github_token=config.knowledge_github_token,
        )
        self.event_store = EventStore(
            file_path=config.event_file,
            gist_id=config.knowledge_gist_id,
            github_token=config.knowledge_github_token,
        )
        self._pending_event_close: dict[tuple[int, int], float] = {}
        self._pending_event_reset: dict[tuple[int, int], float] = {}
        self._event_rolling_users: set[int] = set()
        self._event_processing_missions: set[str] = set()
        self._event_supplement_targets: dict[int, str] = {}
        self._approved_resignations: dict[int, str] = {}
        self.api_usage_tracker = GeminiUsageTracker(
            primary_model=config.gemini_model,
            file_path=config.api_usage_file,
            gist_id=config.knowledge_gist_id,
            github_token=config.knowledge_github_token,
        )
        self.ai_service = ai_service or GeminiChatService(
            api_key=config.gemini_api_key,
            model=config.gemini_model,
            system_instruction=config.system_instruction,
            thinking_level=config.thinking_level,
            fallback_model=config.fallback_model,
            fallback_models=config.all_fallback_models,
            primary_timeout=config.primary_timeout,
            knowledge_provider=self.knowledge_store.build_prompt_section,
            command_provider=self._build_game_commands_prompt_section,
            skill_provider=self.skill_store.build_prompt_section,
            usage_tracker=self.api_usage_tracker,
            openai_api_key=config.openai_api_key,
            openai_exam_model=config.openai_exam_model,
            openai_exam_fallback_model=config.openai_exam_fallback_model,
            openai_base_url=config.openai_base_url,
            openai_exam_timeout=config.openai_exam_timeout,
        )
        self.exam_manager = ExamManager(self)
        self.ticket_manager = TicketManager(self)
        self._commands_registered = False
        self._guild_commands_synced = False
        self._channel_backfilled = False
        self._staff_identities_synced = False

    def get_all_game_commands(self) -> list[GtaAeCommand]:
        """Return merged GTA-AE commands (built-in + custom overrides/additions - disabled)."""
        return self.command_store.merged_commands(GTA_AE_COMMANDS)

    def _build_game_commands_prompt_section(self) -> str:
        """Build official + custom GTA-AE command reference for AI chat."""
        return self.command_store.build_prompt_section(GTA_AE_COMMANDS)

    def get_status(self) -> dict[str, Any]:
        """Return runtime status payload for the HTTP health-check endpoint."""
        latency_ms = round(self.latency * 1000, 1) if self.is_ready() else None
        return {
            "status": "ok",
            "bot_ready": self.is_ready(),
            "bot_user": str(self.user) if self.user else None,
            "guild_count": len(self.guilds),
            "latency_ms": latency_ms,
            "uptime": format_uptime(self.started_at),
            "ai_enabled": self.ai_service.is_configured,
            "model": self.config.gemini_display_model,
            "fallback_models": list(self.ai_service.fallback_models),
            "thinking_level": self.config.thinking_level or "default",
            "ai_chat_channel_id": self.config.ai_chat_channel_id,
            "ai_chat_channel_ids": list(self.config.all_ai_chat_channel_ids),
            "knowledge_count": len(self.knowledge_store.list_entries()),
            "skill_count": len(self.skill_store.list_entries()),
            "custom_command_count": len(self.command_store.list_custom_commands()),
            "total_command_count": len(self.get_all_game_commands()),
            "cloud_backup": self.knowledge_store.cloud_backup_enabled,
            "cloud_backup_error": self.knowledge_store.last_cloud_error,
        }

    def is_event_manager(self, user: Any) -> bool:
        """Return True if user holds Manager Department, Người quản lí, Quyền quản lí, or owner."""
        if is_knowledge_manager(user, self.config):
            return True
        extra_roles = {"manager department", "người quản lí", "người quản lý", "quyền quản lí", "quyền quản lý"}
        roles = getattr(user, "roles", None) or ()
        return any((getattr(role, "name", "") or "").strip().lower() in extra_roles for role in roles)

    def is_api_manager(self, user: Any) -> bool:
        """Return True if user holds a management/leadership role or Administrator permission."""
        if self.is_event_manager(user):
            return True
        guild_perms = getattr(user, "guild_permissions", None)
        if guild_perms is not None and getattr(guild_perms, "administrator", False):
            return True
        leadership_keywords = (
            "quản lí",
            "quản lý",
            "ban lãnh đạo",
            "ban lanh dao",
            "lãnh đạo",
            "lanh dao",
            "manager",
            "owner",
            "admin",
            "founder",
            "director",
        )
        roles = getattr(user, "roles", None) or ()
        for role in roles:
            role_name = (getattr(role, "name", "") or "").strip().lower()
            if any(keyword in role_name for keyword in leadership_keywords):
                return True
        return False

    async def _build_api_embed(self) -> discord.Embed:
        """Ping the active Gemini model (0 generation tokens) and render the 3-section status embed."""
        snapshot = self.ai_service.usage_tracker.snapshot()
        ping = await ping_active_model(self.config.gemini_api_key, snapshot.active_model)
        return build_api_status_embed(
            snapshot,
            ping,
            rpd_limit=self.config.api_rpd_limit,
            rpm_limit=self.config.api_rpm_limit,
            tpm_limit=self.config.api_tpm_limit,
            display_primary_model=self.config.gemini_display_model,
            display_fallback_model=self.config.gemini_display_fallback_model,
        )

    async def setup_hook(self) -> None:
        """Load persisted knowledge, skills, commands, events & API usage, register views, and sync commands."""
        await self.knowledge_store.async_load()
        await self.skill_store.async_load()
        await self.command_store.async_load()
        await self.event_store.async_load()
        await self.ai_service.usage_tracker.async_load()

        self.add_view(EventPanelView(self))
        self.add_view(ExamPanelView(self))
        self.add_view(CloseExamChannelView(self))
        self.add_view(TicketPanelView(self))
        self.add_view(TicketRoomControlView(self))
        self.add_dynamic_items(DynamicEventButton)

        if not self._commands_registered:
            self._register_commands()
            self._commands_registered = True

        try:
            if self.config.guild_id is not None:
                guild = discord.Object(id=self.config.guild_id)
                self.tree.copy_global_to(guild=guild)
                synced = await self.tree.sync(guild=guild)
                logger.info("Synced %d slash commands to guild %s", len(synced), self.config.guild_id)
            else:
                synced = await self.tree.sync()
                logger.info("Synced %d global slash commands", len(synced))
        except discord.HTTPException as exc:
            logger.warning(
                "Slash command sync failed (status=%s); continuing bot startup",
                getattr(exc, "status", None),
            )

    async def close(self) -> None:
        """Flush today's API usage counters to Cloud Gist before shutting down."""
        try:
            await self.ai_service.usage_tracker.flush_cloud()
        except Exception:
            logger.warning("Failed to flush API usage on shutdown", exc_info=True)
        await super().close()

    async def on_ready(self) -> None:
        """Log connection status and set bot presence."""
        logger.info(
            "Bot online as %s (ID: %s) in %d server(s)",
            self.user,
            self.user.id if self.user else "?",
            len(self.guilds),
        )
        activity = discord.Activity(
            type=discord.ActivityType.listening,
            name="#chat-với-ai",
        )
        await self.change_presence(status=discord.Status.online, activity=activity)

        if not self._guild_commands_synced and self.guilds:
            self._guild_commands_synced = True
            for guild in self.guilds:
                try:
                    self.tree.copy_global_to(guild=guild)
                    synced = await self.tree.sync(guild=guild)
                    logger.info(
                        "Direct-synced %d slash commands to server %s (%s)",
                        len(synced),
                        guild.name,
                        guild.id,
                    )
                except discord.HTTPException as exc:
                    logger.warning(
                        "Direct guild slash sync failed for %s (status=%s)",
                        guild.id,
                        getattr(exc, "status", None),
                    )

        if not self._channel_backfilled:
            self._channel_backfilled = True
            await self._backfill_knowledge_channel()

        if not self._staff_identities_synced:
            self._staff_identities_synced = True
            await self._sync_staff_identities()

        self.exam_manager.start_cleanup_loop()
        self.ticket_manager.start_cleanup_loop()

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """Track voice joins in `/tickets` interview mics so active mics are not auto-deleted."""
        self.ticket_manager.record_voice_state(member, before, after)

    async def _sync_staff_identities(
        self, rename_limit: int = 80, resign_limit: int = 100
    ) -> tuple[int, int]:
        """Sync active STAFF roster, approved renames, and prune approved resignations."""
        roster_count = 0
        rename_count = 0
        pruned_count = 0
        changed = False

        # 1. Load latest roster message from #danh-sach-doi-ngu
        if self.config.staff_roster_channel_id is not None:
            roster_ch = await _fetch_text_channel(self, self.config.staff_roster_channel_id)
            if roster_ch is not None and hasattr(roster_ch, "history"):
                try:
                    async for msg in roster_ch.history(limit=10):
                        names = parse_staff_roster_names(extract_message_knowledge_text(msg))
                        if names:
                            prev_roster = list(self.event_store.staff_roster)
                            await self.event_store.update_staff_roster(names, save=False)
                            roster_count = len(self.event_store.staff_roster)
                            if self.event_store.staff_roster != prev_roster:
                                changed = True
                            break
                except (discord.Forbidden, discord.HTTPException):
                    logger.warning(
                        "Could not read staff roster channel %s",
                        self.config.staff_roster_channel_id,
                    )

        # 2. Replay recent approved rename applications in #rename oldest-first
        if self.config.rename_channel_id is not None:
            rename_ch = await _fetch_text_channel(self, self.config.rename_channel_id)
            if rename_ch is not None and hasattr(rename_ch, "history"):
                applications: dict[int, tuple[int, str, str]] = {}
                try:
                    async for msg in rename_ch.history(limit=rename_limit, oldest_first=True):
                        if msg.author.bot:
                            continue
                        content = msg.content or ""
                        parsed = parse_rename_application(content)
                        if parsed is not None:
                            applications[msg.id] = (msg.author.id, parsed[0], parsed[1])
                            continue
                        ref = getattr(msg, "reference", None)
                        ref_id = getattr(ref, "message_id", None) if ref is not None else None
                        if (
                            ref_id in applications
                            and self.is_api_manager(msg.author)
                            and is_rename_approval(content)
                        ):
                            applicant_id, old_name, new_name = applications[ref_id]
                            prev_char = self.event_store.user_characters.get(str(applicant_id))
                            canonical = await self.event_store.apply_character_rename(
                                applicant_id, old_name, new_name, save=False
                            )
                            rename_count += 1
                            if prev_char != canonical:
                                changed = True
                except (discord.Forbidden, discord.HTTPException):
                    logger.warning(
                        "Could not read rename channel %s",
                        self.config.rename_channel_id,
                    )

        # 3. Scan #don-nghi-viec for approved resignations and prune departed users not in #danh-sach-doi-ngu
        if self.config.resign_channel_id is not None:
            resign_ch = await _fetch_text_channel(self, self.config.resign_channel_id)
            if resign_ch is not None and hasattr(resign_ch, "history"):
                resign_apps: dict[int, tuple[int, str]] = {}
                try:
                    async for msg in resign_ch.history(limit=resign_limit, oldest_first=True):
                        if msg.author.bot:
                            continue
                        content = msg.content or ""
                        parsed_name = parse_resign_application(content)
                        if parsed_name is not None:
                            resign_apps[msg.id] = (msg.author.id, parsed_name)
                            continue
                        ref = getattr(msg, "reference", None)
                        ref_id = getattr(ref, "message_id", None) if ref is not None else None
                        if (
                            ref_id in resign_apps
                            and self.is_api_manager(msg.author)
                            and is_resign_approval(content)
                        ):
                            applicant_id, resigned_name = resign_apps[ref_id]
                            self._approved_resignations[applicant_id] = resigned_name
                except (discord.Forbidden, discord.HTTPException):
                    logger.warning(
                        "Could not read resign channel %s",
                        self.config.resign_channel_id,
                    )

            pruned = await self.event_store.prune_resigned_user_characters(
                self._approved_resignations, save=False
            )
            if pruned:
                pruned_count = len(pruned)
                changed = True

        if changed:
            await self.event_store.save()
        if roster_count or rename_count or pruned_count:
            logger.info(
                "Synced STAFF identities: %d roster member(s), %d approved rename(s), %d resigned binding(s) pruned",
                roster_count,
                rename_count,
                pruned_count,
            )
        return roster_count, rename_count

    def _is_bot_tagged(self, message: Any) -> bool:
        """Return True if this bot is directly tagged in the message (excluding @everyone)."""
        if self.user is None:
            return False
        if not getattr(message, "mention_everyone", False) and self.user.mentioned_in(message):
            return True
        bot_id = self.user.id
        raw = extract_message_knowledge_text(message)
        return f"<@{bot_id}>" in raw or f"<@!{bot_id}>" in raw

    async def _ingest_trusted_bot_message(self, message: Any) -> tuple[Any, bool] | None:
        """Ingest a message from a trusted bot, upserting nightly help tables in place."""
        raw_content = extract_message_knowledge_text(message)
        if self.user is not None and raw_content:
            raw_content = strip_bot_mention(raw_content, self.user.id)
        if not raw_content:
            return None

        report_key, formatted_content = classify_staff_help_report(raw_content)
        author = str(message.author)
        if report_key is not None:
            entry, updated = await self.knowledge_store.upsert(
                report_key, formatted_content, author=author, scope="chat"
            )
            return entry, updated

        entry = await self.knowledge_store.add(formatted_content, author=author)
        return entry, False

    async def _backfill_knowledge_channel(self, limit: int = 100) -> int:
        """Restore knowledge from #cap-nhat-kien-thuc-ai history when the store is empty."""
        if self.config.knowledge_channel_id is None:
            return 0
        if self.knowledge_store.list_entries():
            return 0

        channel = self.get_channel(self.config.knowledge_channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(self.config.knowledge_channel_id)
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                logger.warning("Could not access knowledge channel %s for backfill", self.config.knowledge_channel_id)
                return 0

        if not hasattr(channel, "history"):
            return 0

        seen: set[str] = set()
        added = 0
        try:
            async for msg in channel.history(limit=limit, oldest_first=True):
                if self.user is not None and msg.author.id == self.user.id:
                    continue
                if msg.type not in (discord.MessageType.default, discord.MessageType.reply):
                    continue

                if msg.author.bot:
                    if self._is_bot_tagged(msg) and is_trusted_knowledge_bot(
                        msg.author, self.config
                    ):
                        ingested = await self._ingest_trusted_bot_message(msg)
                        if ingested is not None and not ingested[1]:
                            added += 1
                    continue

                content = ""
                if self._is_bot_tagged(msg) and is_knowledge_manager(msg.author, self.config):
                    cleaned = (msg.content or "").strip()
                    if self.user is not None:
                        cleaned = strip_bot_mention(cleaned, self.user.id)
                    parsed = parse_dm_knowledge_command(cleaned)
                    if parsed is None:
                        content = cleaned
                    elif parsed[0] == "add":
                        content = parsed[1]

                if content and content not in seen:
                    await self.knowledge_store.add(content, author=str(msg.author))
                    seen.add(content)
                    added += 1
        except (discord.Forbidden, discord.HTTPException):
            logger.warning("Failed to read history of knowledge channel %s", self.config.knowledge_channel_id, exc_info=True)

        if added:
            logger.info("Restored %d knowledge entries from channel %s", added, self.config.knowledge_channel_id)
        return added

    def _permission_denied_message(self) -> str:
        managers = ", ".join(self.config.manager_usernames) or "_ngkhoi.9999"
        return (
            f"Bạn không có quyền cập nhật kiến thức cho bot. "
            f"Cần có Role **`{self.config.manager_role_name}`** trong server "
            f"hoặc là tài khoản **`{managers}`**."
        )

    def _owner_only_message(self) -> str:
        managers = ", ".join(self.config.manager_usernames) or "_ngkhoi.9999"
        return f"Chỉ tài khoản **`{managers}`** mới có quyền sử dụng lệnh này."

    async def _execute_knowledge_command(
        self,
        action: str,
        arg: str,
        *,
        author: str,
        media: Sequence[MediaInput] | None = None,
        text_blocks: Sequence[str] | None = None,
        source_names: Sequence[str] | None = None,
        scope: str = "all",
    ) -> str:
        """Run add/list/remove knowledge actions shared by slash commands and DM updates."""
        if action == "add":
            cleaned_arg = arg.strip()
            if text_blocks:
                text_blocks = [t for t in text_blocks if not t.startswith("[Hệ thống:")]
            has_media = bool(media)
            has_text_files = bool(text_blocks)
            if not cleaned_arg and not has_media and not has_text_files:
                return "Hãy nhập nội dung kiến thức, link hoặc đính kèm file/ảnh cần dạy cho bot."

            combined_input = cleaned_arg
            if has_text_files:
                files_section = "\n\n".join(text_blocks or ())
                combined_input = (
                    f"{cleaned_arg}\n\n{files_section}".strip() if cleaned_arg else files_section
                )

            has_urls = contains_url(cleaned_arg)
            needs_extraction = has_urls or has_media or has_text_files

            stored_content = combined_input
            extracted_ok = False
            if needs_extraction:
                if not self.ai_service.is_configured:
                    if not cleaned_arg and not has_text_files:
                        return "Chưa cấu hình GEMINI_API_KEY nên bot không thể đọc file/ảnh đính kèm."
                else:
                    sources: list[str] = []
                    if source_names:
                        sources.extend(source_names[:4])
                    if has_urls:
                        sources.extend(extract_urls(cleaned_arg)[:3])
                    source_label = ", ".join(sources) if sources else "tài liệu đính kèm"
                    try:
                        summary = await self.ai_service.summarize_knowledge_source(
                            combined_input, media=media
                        )
                        prefix = (
                            f"[Kiến thức từ link: {source_label}]"
                            if has_urls and not source_names
                            else f"[Kiến thức từ nguồn: {source_label}]"
                        )
                        stored_content = f"{prefix}\n{summary}"
                        extracted_ok = True
                    except Exception:
                        logger.warning(
                            "Failed to extract knowledge from source (%s)",
                            source_label,
                            exc_info=True,
                        )
                        if not cleaned_arg and not has_text_files:
                            return "Không thể trích xuất nội dung từ file/ảnh đính kèm. Vui lòng thử lại sau."

            resolved_scope = normalize_knowledge_scope(scope)
            entry = await self.knowledge_store.add(
                stored_content, author=author, scope=resolved_scope
            )
            self.ai_service.reset_all_sessions()
            total = len(self.knowledge_store.list_entries())
            scope_note = (
                "Chỉ Chat AI" if entry.scope == "chat" else "Chat AI + Thi thử (lọc an toàn)"
            )
            if extracted_ok:
                action_label = "Đã đọc link" if has_urls and not source_names else "Đã đọc tài liệu"
                return (
                    f"{action_label}, cô đọng và lưu kiến thức **#{entry.id}** "
                    f"[{scope_note}] lên kho (tổng **{total}** mục):\n"
                    f"{entry.content}"
                )
            return (
                f"Đã tiếp thu kiến thức **#{entry.id}** [{scope_note}] (tổng cộng đang nhớ **{total}** mục):\n"
                f"> {entry.content}"
            )

        if action == "list":
            entries = self.knowledge_store.list_entries()
            if not entries:
                return "Hiện bot chưa được dạy kiến thức bổ sung nào."
            lines = [f"**Kho kiến thức của bot ({len(entries)} mục):**"]
            for entry in entries:
                scope_badge = " `[Chỉ Chat]`" if entry.scope == "chat" else ""
                lines.append(f"- **#{entry.id}**{scope_badge}: {entry.content} *(bởi `{entry.author}`)*")
            return "\n".join(lines)

        if action == "remove":
            cleaned = arg.strip().lower()
            if not cleaned:
                return "Hãy nhập số ID cần xóa (vd: `1`)."
            try:
                entry_id = int(cleaned.lstrip("#"))
            except ValueError:
                return "ID không hợp lệ. Chỉ hỗ trợ xóa từng mục theo số ID (vd: `1`)."

            removed = await self.knowledge_store.remove(entry_id)
            if removed is None:
                return f"Không tìm thấy kiến thức **#{entry_id}**."
            self.ai_service.reset_all_sessions()
            return f"Đã xóa kiến thức **#{removed.id}**: {removed.content}"

        return "Lệnh kiến thức không hợp lệ."

    async def _execute_game_command_action(
        self,
        action: str,
        arg: str,
        *,
        author: str,
        category: str = "custom",
        media: Sequence[MediaInput] | None = None,
        text_blocks: Sequence[str] | None = None,
    ) -> str:
        """Run add/list/remove actions for `/themlenh`, `/dslenh`, and `/xoalenh`."""
        if action == "add":
            cleaned_arg = arg.strip()
            usable_text_blocks = [
                t for t in (text_blocks or ()) if not t.startswith("[Hệ thống:")
            ]
            has_media = bool(media)
            has_text_files = bool(usable_text_blocks)
            if not cleaned_arg and not has_media and not has_text_files:
                return (
                    "Hãy nhập lệnh theo dạng `/tenlenh : công dụng` (có thể nhập nhiều dòng hoặc ngăn cách bằng `;`) "
                    "hoặc đính kèm ảnh chụp/file danh sách lệnh."
                )

            combined_text = cleaned_arg
            if has_text_files:
                files_section = "\n".join(usable_text_blocks)
                combined_text = (
                    f"{cleaned_arg}\n{files_section}".strip() if cleaned_arg else files_section
                )

            parsed_items = parse_command_lines(combined_text)
            used_ai_extract = False
            if has_media or (not parsed_items and combined_text):
                if not self.ai_service.is_configured:
                    if not parsed_items:
                        return (
                            "Không đọc được lệnh theo định dạng `/tenlenh : công dụng` "
                            "và bot chưa cấu hình `GEMINI_API_KEY` để quét ảnh/văn bản tự do."
                        )
                else:
                    try:
                        extracted = await self.ai_service.extract_commands_from_source(
                            combined_text, media=media
                        )
                        ai_items = parse_command_lines(extracted)
                        if ai_items:
                            used_ai_extract = True
                            # Merge direct parsed text + AI-extracted commands (AI results first, direct text overrides)
                            merged_pairs: dict[str, tuple[str, str]] = {}
                            for c, m in ai_items:
                                merged_pairs[c.lower()] = (c, m)
                            for c, m in parsed_items:
                                merged_pairs[c.lower()] = (c, m)
                            parsed_items = list(merged_pairs.values())
                    except Exception:
                        logger.warning("Failed to extract game commands via Gemini", exc_info=True)
                        if not parsed_items:
                            return (
                                "Không thể quét danh sách lệnh từ ảnh/tài liệu đính kèm. "
                                "Bạn hãy thử gửi ảnh rõ hơn hoặc nhập dạng `/tenlenh : công dụng` nhé."
                            )

            if not parsed_items:
                return (
                    "Không tìm thấy lệnh hợp lệ nào. Hãy nhập theo định dạng:\n"
                    "`/tenlenh : công dụng của lệnh` *(nhiều lệnh có thể xuống dòng hoặc ngăn bằng `;`)*."
                )

            try:
                added, updated = await self.command_store.upsert_many(
                    parsed_items,
                    author=author,
                    category=category or "custom",
                    base_commands=GTA_AE_COMMANDS,
                )
            except ValueError as exc:
                return str(exc)

            self.ai_service.reset_all_sessions()
            total_active = len(self.get_all_game_commands())
            custom_total = len(self.command_store.list_custom_commands())
            header = (
                "Đã quét ảnh/tài liệu và cập nhật kho lệnh game"
                if used_ai_extract
                else "Đã cập nhật kho lệnh game"
            )
            lines = [
                f"{header} (dùng chung cho **Chat AI** & **`/thithu`** — tổng đang hoạt động: **{total_active}** lệnh, tùy chỉnh: **{custom_total}**):"
            ]
            if added:
                lines.append(f"**Đã thêm mới ({len(added)}):**")
                for item in added[:25]:
                    lines.append(f"- `{item.command}` : {item.meaning}")
                if len(added) > 25:
                    lines.append(f"- *(...và {len(added) - 25} lệnh khác)*")
            if updated:
                lines.append(f"**Đã cập nhật / ghi đè ({len(updated)}):**")
                for item in updated[:25]:
                    lines.append(f"- `{item.command}` : {item.meaning}")
                if len(updated) > 25:
                    lines.append(f"- *(...và {len(updated) - 25} lệnh khác)*")
            return "\n".join(lines)

        if action == "list":
            keyword = arg.strip().lower()
            active_all = self.get_all_game_commands()
            custom_list = self.command_store.list_custom_commands()
            disabled_list = self.command_store.list_disabled_keys()

            if keyword:
                matches = [
                    cmd
                    for cmd in active_all
                    if keyword in cmd.command.lower()
                    or keyword in cmd.meaning.lower()
                    or keyword in cmd.category.lower()
                ]
                if not matches:
                    return f"Không tìm thấy lệnh game nào khớp từ khóa `{arg.strip()}`."
                lines = [f"**Kết quả tìm lệnh khớp `{arg.strip()}` ({len(matches)} lệnh):**"]
                for cmd in matches:
                    lines.append(f"- `{cmd.command}` : {cmd.meaning}")
                return "\n".join(lines)

            lines = [
                f"**Kho lệnh game GTA-AE** (Tổng đang dùng: **{len(active_all)}** lệnh · "
                f"Mặc định sẵn có: **{len(GTA_AE_COMMANDS)}** · Đã thêm/sửa: **{len(custom_list)}** · "
                f"Đang ẩn: **{len(disabled_list)}**)"
            ]
            if not custom_list and not disabled_list:
                lines.append(
                    "Hiện chưa có lệnh tùy chỉnh nào. Dùng `/themlenh` để thêm lệnh mới, "
                    "hoặc `/dslenh bo_loc:<từ khóa>` để tra cứu trong 105+ lệnh mặc định."
                )
            else:
                if custom_list:
                    lines.append("\n**Các lệnh đã thêm / cập nhật qua `/themlenh`:**")
                    for item in custom_list:
                        lines.append(
                            f"- `{item.command}` : {item.meaning} *(nhóm `{item.category}`, bởi `{item.author}`)*"
                        )
                if disabled_list:
                    lines.append(
                        f"\n**Các lệnh mặc định đã ẩn ({len(disabled_list)}):** "
                        + ", ".join(f"`{k}`" for k in disabled_list)
                    )
            return "\n".join(lines)

        if action == "remove":
            cleaned = arg.strip()
            if not cleaned:
                return "Hãy nhập tên lệnh cần xóa (vd: `/testcmd` hoặc `testcmd`)."
            status, display_cmd = await self.command_store.remove_command(
                cleaned, base_commands=GTA_AE_COMMANDS
            )
            if status == "not_found":
                return f"Không tìm thấy lệnh `{display_cmd}` trong kho lệnh đang hoạt động."
            self.ai_service.reset_all_sessions()
            if status == "deleted_custom":
                return f"Đã xóa lệnh `{display_cmd}` khỏi kho lệnh (cả Chat AI và `/thithu`)."
            if status == "reverted_builtin":
                return (
                    f"Đã xóa bản chỉnh sửa của `{display_cmd}` và khôi phục lại mô tả mặc định ban đầu. "
                    f"Nếu muốn ẩn hẳn lệnh này khỏi bot, hãy gõ `/xoalenh {display_cmd}` thêm 1 lần nữa."
                )
            return (
                f"Đã ẩn lệnh mặc định `{display_cmd}` khỏi cả **Chat AI** và **`/thithu`** "
                f"(có thể thêm lại bất cứ lúc nào bằng `/themlenh`)."
            )

        return "Thao tác quản lý lệnh không hợp lệ."

    async def _execute_skill_command(
        self,
        action: str,
        arg: str,
        *,
        author: str,
        media: Sequence[MediaInput] | None = None,
        text_blocks: Sequence[str] | None = None,
        source_names: Sequence[str] | None = None,
    ) -> str:
        """Run add/list/remove behavioral skill actions for `/teachskill`, `/skills`, `/forgetskill`."""
        if action == "add":
            cleaned_arg = arg.strip()
            if text_blocks:
                text_blocks = [t for t in text_blocks if not t.startswith("[Hệ thống:")]
            has_media = bool(media)
            has_text_files = bool(text_blocks)
            if not cleaned_arg and not has_media and not has_text_files:
                return "Hãy nhập quy tắc kỹ năng, link hoặc đính kèm file mẫu để dạy kỹ năng cho bot."

            if len(self.skill_store.list_entries()) >= self.skill_store.max_skills:
                return (
                    f"Đã đạt giới hạn tối đa **{self.skill_store.max_skills} kỹ năng** để tránh tốn token và xung đột hành vi. "
                    "Hãy dùng `/skills` để xem và `/forgetskill <id>` để xóa kỹ năng cũ trước khi thêm mới."
                )

            combined_input = cleaned_arg
            if has_text_files:
                files_section = "\n\n".join(text_blocks or ())
                combined_input = (
                    f"{cleaned_arg}\n\n{files_section}".strip() if cleaned_arg else files_section
                )

            has_urls = contains_url(cleaned_arg)
            needs_distill = (
                has_media
                or has_text_files
                or has_urls
                or len(combined_input) > self.skill_store.max_chars
            )

            stored_content = combined_input
            distilled_ok = False
            if needs_distill:
                if not self.ai_service.is_configured:
                    if has_media or has_urls:
                        return "Chưa cấu hình GEMINI_API_KEY nên bot chưa thể đọc link/file mẫu cho `/teachskill`."
                else:
                    try:
                        summary = await self.ai_service.summarize_skill_source(
                            combined_input, media=media
                        )
                        stored_content = summary
                        distilled_ok = True
                    except Exception:
                        logger.warning(
                            "Failed to distill skill via Gemini", exc_info=True
                        )
                        if has_media and not combined_input:
                            return (
                                "Không thể đọc/cô đọng file đính kèm lúc này. "
                                "Vui lòng thử lại hoặc gõ trực tiếp quy tắc kỹ năng ngắn gọn."
                            )

            try:
                entry = await self.skill_store.add(stored_content, author=author)
            except ValueError as exc:
                return str(exc)

            self.ai_service.reset_all_sessions()
            total = len(self.skill_store.list_entries())
            quota_label = f"{total}/{self.skill_store.max_skills}"
            if distilled_ok:
                source_hint = (
                    f" từ `{', '.join(source_names)}`" if source_names else ""
                )
                return (
                    f"Đã cô đọng{source_hint} và lưu kỹ năng **#{entry.id}** "
                    f"(đang có **{quota_label}** kỹ năng — lưu riêng ở `discord_bot_skills.json`):\n"
                    f"> {entry.content}"
                )
            return (
                f"Đã tiếp thu kỹ năng **#{entry.id}** "
                f"(đang có **{quota_label}** kỹ năng — lưu riêng ở `discord_bot_skills.json`):\n"
                f"> {entry.content}"
            )

        if action == "list":
            entries = self.skill_store.list_entries()
            if not entries:
                return "Hiện bot chưa được dạy kỹ năng xử lý nào. Dùng `/teachskill` để thêm."
            lines = [
                f"**Danh sách kỹ năng của bot ({len(entries)}/{self.skill_store.max_skills} kỹ năng):**"
            ]
            for entry in entries:
                lines.append(f"- **#{entry.id}**: {entry.content} *(bởi `{entry.author}`)*")
            return "\n".join(lines)

        if action == "remove":
            cleaned = arg.strip().lower()
            if not cleaned:
                return "Hãy nhập số ID kỹ năng cần xóa (vd: `1`)."
            try:
                entry_id = int(cleaned.lstrip("#"))
            except ValueError:
                return "ID không hợp lệ. Chỉ hỗ trợ xóa từng kỹ năng theo số ID (vd: `1`)."

            removed = await self.skill_store.remove(entry_id)
            if removed is None:
                return f"Không tìm thấy kỹ năng **#{entry_id}**."
            self.ai_service.reset_all_sessions()
            return f"Đã xóa kỹ năng **#{removed.id}**: {removed.content}"

        return "Lệnh kỹ năng không hợp lệ."

    async def _extract_attachments(
        self,
        attachments: Sequence[discord.Attachment],
        *,
        limit: int = MAX_IMAGES_PER_MESSAGE,
    ) -> tuple[list[MediaInput], list[str]]:
        """Download supported image, PDF, Office, audio, video, and text/code attachments."""
        media: list[MediaInput] = []
        text_blocks: list[str] = []

        def _skip_note(filename: str, reason: str) -> None:
            text_blocks.append(
                f"[Hệ thống: không đọc được file `{filename}` — {reason}. "
                "Hãy báo lại cho người dùng biết.]"
            )

        for attachment in attachments:
            if len(media) + len(text_blocks) >= limit:
                break

            filename = attachment.filename or "file"
            content_type = attachment.content_type
            mime_type = resolve_image_mime_type(content_type, filename)
            is_pdf = is_pdf_attachment(content_type, filename)
            is_office = is_office_document(filename)
            audio_mime = None if (mime_type or is_pdf or is_office) else resolve_audio_mime_type(content_type, filename)
            video_mime = (
                None
                if (mime_type or is_pdf or is_office or audio_mime)
                else resolve_video_mime_type(content_type, filename)
            )
            is_text = (
                not (mime_type or is_pdf or is_office or audio_mime or video_mime)
                and is_text_attachment(content_type, filename)
            )

            if is_legacy_office_document(filename):
                _skip_note(
                    filename,
                    "định dạng Office cũ (.doc/.xls/.ppt) chưa hỗ trợ, vui lòng lưu lại thành .docx/.xlsx/.pptx hoặc PDF",
                )
                continue

            if not (mime_type or is_pdf or is_office or audio_mime or video_mime or is_text):
                _skip_note(filename, "định dạng file chưa được hỗ trợ")
                continue

            if is_text:
                max_size = MAX_TEXT_FILE_BYTES
            elif is_office:
                max_size = MAX_OFFICE_FILE_BYTES
            elif audio_mime:
                max_size = MAX_AUDIO_BYTES
            elif video_mime:
                max_size = MAX_VIDEO_BYTES
            else:
                max_size = MAX_IMAGE_BYTES

            if attachment.size > max_size:
                logger.info(
                    "Skipping oversized attachment %s (%d bytes)",
                    filename,
                    attachment.size,
                )
                _skip_note(filename, f"file vượt quá giới hạn {max_size // (1024 * 1024) or 1} MB")
                continue

            try:
                raw_bytes = await attachment.read()
            except Exception:
                logger.warning("Failed to download attachment %s", filename, exc_info=True)
                _skip_note(filename, "tải file từ Discord thất bại")
                continue

            if len(raw_bytes) > max_size:
                _skip_note(filename, f"file vượt quá giới hạn {max_size // (1024 * 1024) or 1} MB")
                continue

            if mime_type:
                media.append(ImageInput.from_bytes(raw_bytes, mime_type))
            elif is_pdf:
                media.append(DocumentInput.from_bytes(raw_bytes, "application/pdf"))
            elif audio_mime:
                media.append(AudioInput.from_bytes(raw_bytes, audio_mime))
            elif video_mime:
                media.append(VideoInput.from_bytes(raw_bytes, video_mime))
            else:
                if is_office:
                    try:
                        decoded = (
                            await asyncio.to_thread(extract_document_text, raw_bytes, filename)
                        ).strip()
                    except UnsupportedDocumentError as exc:
                        _skip_note(filename, str(exc))
                        continue
                    except Exception:
                        logger.warning("Failed to parse document %s", filename, exc_info=True)
                        _skip_note(filename, "không phân tích được nội dung file")
                        continue
                    if not decoded:
                        _skip_note(filename, "file không có nội dung chữ (có thể chỉ chứa hình ảnh)")
                        continue
                else:
                    decoded = raw_bytes.decode("utf-8", errors="replace").strip()
                if decoded:
                    if len(decoded) > MAX_TEXT_FILE_CHARS:
                        decoded = decoded[:MAX_TEXT_FILE_CHARS] + "\n... (đã cắt bớt do file quá dài)"
                    text_blocks.append(f"[Nội dung file `{filename}`]:\n```\n{decoded}\n```")

        return media, text_blocks

    async def _collect_message_attachments(
        self, message: discord.Message
    ) -> tuple[list[MediaInput], list[str]]:
        """Collect supported attachments from the message and, if replying, its parent."""
        media, text_blocks = await self._extract_attachments(
            message.attachments, limit=MAX_IMAGES_PER_MESSAGE
        )
        remaining = MAX_IMAGES_PER_MESSAGE - (len(media) + len(text_blocks))
        if remaining <= 0 or not message.reference or not message.reference.message_id:
            return media, text_blocks

        ref_message: discord.Message | None = None
        if isinstance(message.reference.resolved, discord.Message):
            ref_message = message.reference.resolved
        else:
            try:
                ref_message = await message.channel.fetch_message(message.reference.message_id)
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                ref_message = None

        if ref_message and ref_message.attachments:
            ref_media, ref_texts = await self._extract_attachments(
                ref_message.attachments, limit=remaining
            )
            media.extend(ref_media)
            text_blocks.extend(ref_texts)

        return media, text_blocks

    async def _stream_reply(
        self,
        session_key: str,
        prompt: str,
        send_initial: Callable[[str], Awaitable[Any]],
        edit_message: Callable[[Any, str], Awaitable[Any]],
        send_extra: Callable[[str], Awaitable[Any]],
        images: Sequence[ImageInput] | None = None,
    ) -> None:
        """Stream Gemini text deltas and progressively update the Discord response."""
        buffer: list[str] = []
        sent_message: Any | None = None
        last_rendered = ""
        last_edit_at = 0.0

        async for delta in self.ai_service.stream_ask(session_key, prompt, images=images):
            buffer.append(delta)
            accumulated = "".join(buffer)
            if not accumulated.strip():
                continue

            now = time.monotonic()
            if sent_message is None:
                preview = build_stream_preview(accumulated, finished=False)
                sent_message = await send_initial(preview)
                last_rendered = preview
                last_edit_at = now
            elif now - last_edit_at >= STREAM_EDIT_INTERVAL_SECONDS:
                preview = build_stream_preview(accumulated, finished=False)
                if preview != last_rendered:
                    await edit_message(sent_message, preview)
                    last_rendered = preview
                    last_edit_at = now

        final_text = "".join(buffer).strip()
        chunks = split_message(final_text) or [
            "(Mình không nhận được nội dung phản hồi từ mô hình.)"
        ]

        if sent_message is None:
            sent_message = await send_initial(chunks[0])
        elif chunks[0] != last_rendered:
            await edit_message(sent_message, chunks[0])

        for extra_chunk in chunks[1:]:
            await send_extra(extra_chunk)

    async def on_message(self, message: discord.Message) -> None:
        """Handle trusted bot ingestion, DM live knowledge updates, and AI chat."""
        if self.user is not None and message.author.id == self.user.id:
            return

        # Capture answers inside active private exam threads (anti-edit) and skip AI chat there
        if self.exam_manager.record_thread_message(message):
            return

        # Record human chat activity inside /tickets rooms so active rooms won't auto-delete after 15m
        self.ticket_manager.record_room_message(message)

        if not getattr(message.author, "bot", False):
            raw_cmd = (message.content or "").strip().lower()
            if raw_cmd in ("/api", "!api"):
                if not self.is_api_manager(message.author):
                    await message.reply(
                        "Bạn không có quyền xem trạng thái API (chỉ dành cho Quản lí / Ban lãnh đạo).",
                        mention_author=False,
                        delete_after=10.0,
                    )
                    return
                async with message.channel.typing():
                    embed = await self._build_api_embed()
                await message.reply(embed=embed, mention_author=False)
                return

        is_dm = isinstance(message.channel, discord.DMChannel)

        # Handle "DONE" confirmation for /sukien tat
        close_key = (message.channel.id, message.author.id)
        close_deadline = self._pending_event_close.get(close_key)
        if close_deadline is not None:
            if time.monotonic() > close_deadline:
                self._pending_event_close.pop(close_key, None)
            elif message.content.strip().upper() == "DONE":
                self._pending_event_close.pop(close_key, None)
                cleared_rewards = await self.event_store.close_event()
                await message.reply(
                    "### ✅ Đã đóng sự kiện\n"
                    f"> Đã xóa **`{cleared_rewards}`** dữ liệu phần thưởng của đợt sự kiện.\n"
                    "-# Toàn bộ **Điểm thi đua** của các thành viên vẫn được giữ nguyên.",
                    mention_author=False,
                )
                return

        # Handle "RESET" confirmation for /sukien reset
        reset_deadline = self._pending_event_reset.get(close_key)
        if reset_deadline is not None:
            if time.monotonic() > reset_deadline:
                self._pending_event_reset.pop(close_key, None)
            elif message.content.strip().upper() == "RESET":
                self._pending_event_reset.pop(close_key, None)
                cleared_players = await self.event_store.reset_leaderboard()
                await message.reply(
                    "### 🗑️ Đã xóa sạch dữ liệu bảng xếp hạng\n"
                    f"> Đã xóa điểm của **`{cleared_players}`** thành viên cùng toàn bộ đơn chờ & cooldown.\n"
                    "-# Bảng xếp hạng `/xemtop` đã được làm mới từ đầu.",
                    mention_author=False,
                )
                return

        if message.author.bot:
            if (
                not is_dm
                and self.config.staff_roster_channel_id is not None
                and message.channel.id == self.config.staff_roster_channel_id
                and is_trusted_knowledge_bot(message.author, self.config)
            ):
                names = parse_staff_roster_names(extract_message_knowledge_text(message))
                if names:
                    await self.event_store.update_staff_roster(names)
                    pruned = await self.event_store.prune_resigned_user_characters(
                        self._approved_resignations
                    )
                    logger.info(
                        "Updated STAFF roster from trusted bot (%d members, %d resigned pruned)",
                        len(names),
                        len(pruned),
                    )
                return
            if (
                not is_dm
                and self.config.knowledge_channel_id is not None
                and message.channel.id == self.config.knowledge_channel_id
                and self._is_bot_tagged(message)
                and is_trusted_knowledge_bot(message.author, self.config)
            ):
                ingested = await self._ingest_trusted_bot_message(message)
                if ingested is not None:
                    entry, updated = ingested
                    logger.info(
                        "%s knowledge #%d from trusted bot %s (key=%s)",
                        "Updated" if updated else "Auto-learned",
                        entry.id,
                        message.author,
                        entry.key,
                    )
                    try:
                        await message.add_reaction("✅")
                    except (discord.Forbidden, discord.HTTPException):
                        pass
            return

        # Live roster update by human manager in #danh-sach-doi-ngu
        if (
            not is_dm
            and self.config.staff_roster_channel_id is not None
            and message.channel.id == self.config.staff_roster_channel_id
            and self.is_api_manager(message.author)
        ):
            names = parse_staff_roster_names(message.content or "")
            if names:
                await self.event_store.update_staff_roster(names)
                pruned = await self.event_store.prune_resigned_user_characters(
                    self._approved_resignations
                )
                logger.info(
                    "Updated STAFF roster from %s (%d members, %d resigned pruned)",
                    message.author,
                    len(names),
                    len(pruned),
                )

        # Live resignation approval in #don-nghi-viec (reply "Duyệt" by a manager)
        if (
            not is_dm
            and self.config.resign_channel_id is not None
            and message.channel.id == self.config.resign_channel_id
            and self.is_api_manager(message.author)
            and message.reference
            and message.reference.message_id
            and is_resign_approval(message.content or "")
        ):
            ref_msg: discord.Message | None = None
            if isinstance(message.reference.resolved, discord.Message):
                ref_msg = message.reference.resolved
            else:
                try:
                    ref_msg = await message.channel.fetch_message(message.reference.message_id)
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    ref_msg = None
            if ref_msg is not None and not ref_msg.author.bot:
                resigned_name = parse_resign_application(ref_msg.content or "")
                if resigned_name is not None:
                    self._approved_resignations[ref_msg.author.id] = resigned_name
                    # Refresh latest #danh-sach-doi-ngu so we verify they are no longer listed
                    if self.config.staff_roster_channel_id is not None:
                        roster_ch = await _fetch_text_channel(
                            self, self.config.staff_roster_channel_id
                        )
                        if roster_ch is not None and hasattr(roster_ch, "history"):
                            try:
                                async for rmsg in roster_ch.history(limit=5):
                                    rnames = parse_staff_roster_names(
                                        extract_message_knowledge_text(rmsg)
                                    )
                                    if rnames:
                                        await self.event_store.update_staff_roster(
                                            rnames, save=False
                                        )
                                        break
                            except (discord.Forbidden, discord.HTTPException):
                                pass
                    pruned = await self.event_store.prune_resigned_user_characters(
                        self._approved_resignations
                    )
                    logger.info(
                        "Processed approved resignation in #don-nghi-viec for user %s (%s); pruned=%d",
                        ref_msg.author.id,
                        resigned_name,
                        len(pruned),
                    )
            return

        # Live rename approval in #rename (reply "Duyệt" by a manager)
        if (
            not is_dm
            and self.config.rename_channel_id is not None
            and message.channel.id == self.config.rename_channel_id
            and self.is_event_manager(message.author)
            and message.reference
            and message.reference.message_id
            and is_rename_approval(message.content or "")
        ):
            ref_msg: discord.Message | None = None
            if isinstance(message.reference.resolved, discord.Message):
                ref_msg = message.reference.resolved
            else:
                try:
                    ref_msg = await message.channel.fetch_message(message.reference.message_id)
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    ref_msg = None
            if ref_msg is not None and not ref_msg.author.bot:
                parsed_rename = parse_rename_application(ref_msg.content or "")
                if parsed_rename is not None:
                    old_name, new_name = parsed_rename
                    canonical = await self.event_store.apply_character_rename(
                        ref_msg.author.id, old_name, new_name
                    )
                    logger.info(
                        "Applied approved rename for user %s: %s -> %s",
                        ref_msg.author.id,
                        old_name,
                        canonical,
                    )
                    try:
                        await message.add_reaction("✅")
                    except (discord.Forbidden, discord.HTTPException):
                        pass
            return

        if is_dm:
            parsed_cmd = parse_dm_knowledge_command(message.content)
            if parsed_cmd is not None:
                if not is_knowledge_manager(message.author, self.config):
                    await message.reply(self._permission_denied_message(), mention_author=False)
                    return

                action, arg = parsed_cmd
                media, text_blocks = (
                    await self._collect_message_attachments(message)
                    if action == "add"
                    else ([], [])
                )
                source_names = (
                    [att.filename for att in message.attachments if att.filename]
                    if action == "add"
                    else []
                )
                reply_text = await self._execute_knowledge_command(
                    action,
                    arg,
                    author=str(message.author),
                    media=media or None,
                    text_blocks=text_blocks or None,
                    source_names=source_names or None,
                )
                for index, chunk in enumerate(split_message(reply_text)):
                    if index == 0:
                        await message.reply(chunk, mention_author=False)
                    else:
                        await message.channel.send(chunk)
                return

        is_mentioned = (
            self.user is not None
            and not message.mention_everyone
            and self.user.mentioned_in(message)
        )

        is_knowledge_channel = (
            not is_dm
            and self.config.knowledge_channel_id is not None
            and message.channel.id == self.config.knowledge_channel_id
        )
        if is_knowledge_channel:
            if not is_mentioned:
                await self.process_commands(message)
                return
            if message.type not in (discord.MessageType.default, discord.MessageType.reply):
                return
            if not is_knowledge_manager(message.author, self.config):
                await message.reply(self._permission_denied_message(), mention_author=False)
                return
            cleaned_text = message.content.strip()
            if self.user is not None:
                cleaned_text = strip_bot_mention(cleaned_text, self.user.id)
            parsed_cmd = parse_dm_knowledge_command(cleaned_text)
            media, text_blocks = await self._collect_message_attachments(message)
            source_names = [att.filename for att in message.attachments if att.filename]
            if parsed_cmd is None:
                if not cleaned_text and not media and not text_blocks:
                    return
                action, arg = ("add", cleaned_text)
            else:
                action, arg = parsed_cmd
            if action == "list" and not is_named_knowledge_owner(message.author, self.config):
                await message.reply(self._owner_only_message(), mention_author=False)
                return
            reply_text = await self._execute_knowledge_command(
                action,
                arg,
                author=str(message.author),
                media=media if action == "add" else None,
                text_blocks=text_blocks if action == "add" else None,
                source_names=source_names if action == "add" else None,
            )
            for index, chunk in enumerate(split_message(reply_text)):
                if index == 0:
                    await message.reply(chunk, mention_author=False)
                else:
                    await message.channel.send(chunk)
            return

        if (
            not is_dm
            and is_mentioned
            and message.channel.id not in self.config.all_ai_chat_channel_ids
            and is_named_knowledge_owner(message.author, self.config)
        ):
            cleaned_text = message.content.strip()
            if self.user is not None:
                cleaned_text = strip_bot_mention(cleaned_text, self.user.id)
            parsed_cmd = parse_dm_knowledge_command(cleaned_text)
            media, text_blocks = await self._collect_message_attachments(message)
            source_names = [att.filename for att in message.attachments if att.filename]
            if parsed_cmd is None:
                if not cleaned_text and not media and not text_blocks:
                    return
                action, arg = ("add", cleaned_text)
            else:
                action, arg = parsed_cmd
            if action == "list" and not is_named_knowledge_owner(message.author, self.config):
                await message.reply(self._owner_only_message(), mention_author=False)
                return
            reply_text = await self._execute_knowledge_command(
                action,
                arg,
                author=str(message.author),
                media=media if action == "add" else None,
                text_blocks=text_blocks if action == "add" else None,
                source_names=source_names if action == "add" else None,
            )
            for index, chunk in enumerate(split_message(reply_text)):
                if index == 0:
                    await message.reply(chunk, mention_author=False)
                else:
                    await message.channel.send(chunk)
            return

        if not should_handle_ai_message(
            channel_id=message.channel.id,
            is_dm=is_dm,
            is_mentioned=is_mentioned,
            ai_chat_channel_ids=self.config.all_ai_chat_channel_ids,
        ):
            await self.process_commands(message)
            return

        if message.type not in (discord.MessageType.default, discord.MessageType.reply):
            return

        prompt = message.content.strip()
        if self.user is not None:
            prompt = strip_bot_mention(prompt, self.user.id)

        images, text_blocks = await self._collect_message_attachments(message)

        if text_blocks:
            files_section = "\n\n".join(text_blocks)
            prompt = f"{prompt}\n\n{files_section}".strip() if prompt else files_section

        if not prompt and not images:
            return

        session_key = make_session_key(message.channel.id, message.author.id)
        try:
            async with _safe_typing(message.channel):
                await self._stream_reply(
                    session_key=session_key,
                    prompt=prompt,
                    images=images,
                    send_initial=lambda text: message.reply(text, mention_author=False),
                    edit_message=lambda msg, text: msg.edit(content=text),
                    send_extra=lambda text: message.channel.send(text),
                )
        except GeminiNotConfiguredError as exc:
            try:
                await message.reply(str(exc), mention_author=False)
            except discord.HTTPException:
                logger.warning("Failed to send GeminiNotConfiguredError reply for message %s", message.id)
        except Exception:
            logger.exception("Failed to generate Gemini response for message %s", message.id)
            try:
                await message.reply(
                    "Xin lỗi, mình gặp lỗi khi gọi Gemini AI. Vui lòng thử lại sau ít phút.",
                    mention_author=False,
                )
            except discord.HTTPException:
                logger.warning("Failed to send error fallback reply for message %s", message.id)

    def _register_commands(self) -> None:
        """Attach slash commands to the bot's CommandTree."""

        @self.tree.command(name="ping", description="Kiểm tra trạng thái online và độ trễ của bot")
        async def ping_command(interaction: discord.Interaction) -> None:
            latency_ms = round(self.latency * 1000)
            await interaction.response.send_message(
                f"Pong! Bot đang online — độ trễ **{latency_ms} ms**."
            )

        @self.tree.command(
            name="api",
            description="Xem tình trạng hoạt động và hạn mức AI hôm nay (Quản lí / Ban lãnh đạo)",
        )
        async def api_command(interaction: discord.Interaction) -> None:
            if not self.is_api_manager(interaction.user):
                await interaction.response.send_message(
                    "Bạn không có quyền xem trạng thái API (chỉ dành cho Quản lí / Ban lãnh đạo).",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(thinking=True)
            embed = await self._build_api_embed()
            await interaction.followup.send(embed=embed)

        @self.tree.command(
            name="thithu",
            description="Mở bảng Luyện tập / Mô phỏng bài thi SA-MP (chỉ mình bạn thấy)",
        )
        async def thithu_command(interaction: discord.Interaction) -> None:
            stored_name = self.event_store.get_user_character_name(interaction.user.id)
            if not stored_name or not is_valid_ingame_name(stored_name):
                await interaction.response.send_modal(ExamIngameNameModal(self))
                return

            panel_text = format_exam_panel_text(ingame_name=stored_name)
            view = ExamPanelView(self)
            await interaction.response.send_message(
                content=panel_text,
                view=view,
                ephemeral=True,
            )

        @self.tree.command(
            name="tickets",
            description="Mở MENU TẠO PHÒNG (chỉ mình bạn thấy)",
        )
        async def tickets_command(interaction: discord.Interaction) -> None:
            menu_text = format_ticket_menu_text()
            view = TicketPanelView(self)
            await interaction.response.send_message(
                content=menu_text,
                view=view,
                ephemeral=True,
            )

        @self.tree.command(
            name="chamdiem",
            description="Quét toàn bộ đoạn chat của kênh và chấm điểm chi tiết từng phần & từng câu hỏi",
        )
        @app_commands.describe(
            che_do="Thang điểm bài thi (mặc định tự nhận diện theo đề trong kênh)",
            thi_sinh="Chỉ định rõ thí sinh (tùy chọn, bỏ trống để bot tự nhận diện)",
            so_tin_nhan="Số tin nhắn tối đa cần quét trong kênh (10 - 500, mặc định 200)",
        )
        @app_commands.choices(
            che_do=[
                app_commands.Choice(name="Tự động nhận diện (mặc định)", value="auto"),
                app_commands.Choice(name="Bài thi Support (10đ)", value="support"),
                app_commands.Choice(name="Bài thi Advisors (10đ)", value="advisors"),
                app_commands.Choice(name="Bài thi Manager Department - M.D", value="md"),
            ]
        )
        async def chamdiem_command(
            interaction: discord.Interaction,
            che_do: app_commands.Choice[str] | None = None,
            thi_sinh: discord.Member | None = None,
            so_tin_nhan: app_commands.Range[int, 10, 500] = MAX_SCAN_MESSAGES_DEFAULT,
        ) -> None:
            if not self.is_api_manager(interaction.user):
                await interaction.response.send_message(
                    "Bạn không có quyền sử dụng `/chamdiem` (chỉ dành cho Quản lí / Manager Department / Ban lãnh đạo).",
                    ephemeral=True,
                )
                return

            channel = interaction.channel
            if channel is None or not hasattr(channel, "history"):
                await interaction.response.send_message(
                    "Lệnh `/chamdiem` chỉ dùng được trong kênh văn bản, phòng thi hoặc khung chat của kênh thoại.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(thinking=True)
            mode_val = che_do.value if che_do is not None else "auto"
            try:
                result = await grade_channel_conversation(
                    self,
                    channel,
                    requested_mode=mode_val,
                    candidate=thi_sinh,
                    message_limit=so_tin_nhan,
                )
                embeds = format_channel_grading_embeds(result)
                await interaction.followup.send(embed=embeds[0])
                for extra_embed in embeds[1:]:
                    await interaction.followup.send(embed=extra_embed)
            except ValueError as exc:
                await interaction.followup.send(str(exc), ephemeral=True)
            except GeminiNotConfiguredError as exc:
                await interaction.followup.send(str(exc), ephemeral=True)
            except discord.Forbidden:
                await interaction.followup.send(
                    "Bot thiếu quyền **Read Message History** (Đọc lịch sử tin nhắn) tại kênh này nên không thể quét để chấm điểm.",
                    ephemeral=True,
                )
            except Exception:
                logger.exception(
                    "Failed to grade channel %s via /chamdiem",
                    getattr(channel, "id", "?"),
                )
                await interaction.followup.send(
                    "Không thể chấm điểm đoạn chat lúc này (AI gặp lỗi kết nối hoặc dữ liệu trả về chưa hợp lệ). Vui lòng thử lại sau vài giây.",
                    ephemeral=True,
                )

        @self.tree.command(
            name="clear",
            description="Xóa số lượng tin nhắn gần nhất tại kênh hiện tại (Quản lí / Ban lãnh đạo)",
        )
        @app_commands.describe(so_luong="Số lượng tin nhắn cần xóa (1 - 1000)")
        async def clear_command(
            interaction: discord.Interaction,
            so_luong: app_commands.Range[int, 1, 1000],
        ) -> None:
            channel = interaction.channel
            perms = interaction.permissions
            has_perm = self.is_api_manager(interaction.user) or bool(
                perms and getattr(perms, "manage_messages", False)
            )
            if not has_perm:
                await interaction.response.send_message(
                    "Bạn không có quyền sử dụng lệnh `/clear` (chỉ dành cho Quản lí / Ban lãnh đạo).",
                    ephemeral=True,
                )
                return

            if channel is None or not hasattr(channel, "purge"):
                await interaction.response.send_message(
                    "Lệnh `/clear` chỉ dùng được trong kênh văn bản hoặc thread của server.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(ephemeral=True, thinking=True)
            try:
                deleted = await channel.purge(limit=so_luong)
                await interaction.followup.send(
                    f"Đã xóa **{len(deleted)}** tin nhắn tại kênh này.",
                    ephemeral=True,
                )
            except discord.Forbidden:
                await interaction.followup.send(
                    "Bot thiếu quyền **Manage Messages** (Quản lý tin nhắn) tại kênh này nên không thể xóa.",
                    ephemeral=True,
                )
            except discord.HTTPException as exc:
                logger.warning("Failed to purge messages in channel %s: %s", channel.id, exc)
                await interaction.followup.send(
                    "Không thể xóa một số tin nhắn (có thể do lỗi kết nối Discord hoặc tin nhắn quá cũ).",
                    ephemeral=True,
                )

        @self.tree.command(name="thi", description="Đếm ngược thời gian theo giây")
        @app_commands.describe(thoi_gian="Thời gian đếm ngược tính theo giây (1 - 3600 giây)")
        async def thi_command(
            interaction: discord.Interaction,
            thoi_gian: app_commands.Range[int, 1, 3600],
        ) -> None:
            await interaction.response.send_message(format_countdown_seconds(thoi_gian))
            message = await interaction.original_response()

            end_at = time.monotonic() + thoi_gian
            last_displayed = thoi_gian

            while True:
                remaining = int(round(end_at - time.monotonic()))
                if remaining <= 0:
                    break

                step = min(countdown_step_interval(remaining), remaining)
                await asyncio.sleep(step)

                remaining = max(0, int(round(end_at - time.monotonic())))
                if remaining <= 0:
                    break

                if remaining != last_displayed:
                    try:
                        await message.edit(content=format_countdown_seconds(remaining))
                        last_displayed = remaining
                    except (discord.NotFound, discord.Forbidden):
                        return
                    except discord.HTTPException:
                        logger.warning("Skipped countdown edit due to Discord HTTP error")

            try:
                await message.edit(content="⏰ Hết giờ !")
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                pass

            try:
                if interaction.channel is not None:
                    await interaction.channel.send(f"{interaction.user.mention} Hết giờ !")
                else:
                    await interaction.followup.send("Hết giờ !")
            except (discord.Forbidden, discord.HTTPException):
                pass

        @self.tree.command(name="info", description="Xem thông tin hoạt động và cấu hình của bot")
        async def info_command(interaction: discord.Interaction) -> None:
            latency_ms = round(self.latency * 1000)
            ai_status = "Đã bật" if self.ai_service.is_configured else "Chưa có GEMINI_API_KEY"
            embed = discord.Embed(
                title="Thông tin Bot Discord",
                color=discord.Color.blurple(),
                timestamp=datetime.now(timezone.utc),
            )
            embed.add_field(name="Trạng thái", value="Online", inline=True)
            embed.add_field(name="Độ trễ", value=f"{latency_ms} ms", inline=True)
            embed.add_field(name="Uptime", value=format_uptime(self.started_at), inline=True)
            embed.add_field(name="Số server", value=str(len(self.guilds)), inline=True)
            embed.add_field(name="Gemini AI", value=ai_status, inline=True)
            embed.add_field(name="Model", value=f"`{self.config.gemini_display_model}`", inline=True)
            if self.ai_service.fallback_models:
                embed.add_field(
                    name="Model dự phòng",
                    value=f"`{self.config.gemini_display_fallback_model}`",
                    inline=True,
                )
            embed.add_field(
                name="Thinking",
                value=f"`{self.config.thinking_level or 'default'}`",
                inline=True,
            )
            if self.config.all_ai_chat_channel_ids:
                embed.add_field(
                    name="Kênh chat AI",
                    value=" ".join(f"<#{cid}>" for cid in self.config.all_ai_chat_channel_ids),
                    inline=True,
                )
            embed.add_field(
                name="Kiến thức đã học",
                value=f"{len(self.knowledge_store.list_entries())} mục",
                inline=True,
            )
            embed.add_field(
                name="Kỹ năng đã học",
                value=f"{len(self.skill_store.list_entries())}/{self.skill_store.max_skills} kỹ năng",
                inline=True,
            )
            embed.add_field(
                name="Lệnh game GTA-AE",
                value=f"{len(self.get_all_game_commands())} lệnh (+{len(self.command_store.list_custom_commands())} tùy chỉnh)",
                inline=True,
            )
            if self.knowledge_store.cloud_backup_enabled:
                backup_status = (
                    f"Lỗi Gist ({self.knowledge_store.last_cloud_error})"
                    if self.knowledge_store.last_cloud_error
                    else "Đã bật (Gist)"
                )
            else:
                backup_status = "Tự đồng bộ kênh"
            embed.add_field(
                name="Sao lưu Cloud",
                value=backup_status,
                inline=True,
            )
            await interaction.response.send_message(embed=embed)

        @self.tree.command(
            name="teach",
            description="Dạy kiến thức từ chữ, link, PDF, Word, Excel, PowerPoint, ảnh, âm thanh, video",
        )
        @app_commands.describe(
            content="Nội dung kiến thức, ghi chú hoặc link trang web công khai (tùy chọn nếu có đính kèm file)",
            file="PDF, Word, Excel, PowerPoint, ảnh, âm thanh, video hoặc file chữ/CSV/JSON/code",
            pham_vi="Phạm vi sử dụng: mặc định dùng cho cả Chat AI & /thithu (đã lọc an toàn), hoặc Chỉ Chat AI",
        )
        @app_commands.choices(
            pham_vi=[
                app_commands.Choice(name="Chat AI + Thi thử (mặc định)", value="all"),
                app_commands.Choice(name="Chỉ Chat AI (không đưa vào /thithu)", value="chat"),
            ]
        )
        async def teach_command(
            interaction: discord.Interaction,
            content: str = "",
            file: discord.Attachment | None = None,
            pham_vi: app_commands.Choice[str] | None = None,
        ) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            if not content.strip() and file is None:
                await interaction.response.send_message(
                    "Hãy nhập nội dung/link hoặc đính kèm file/ảnh để dạy cho bot nhé.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(ephemeral=True, thinking=True)

            media: list[MediaInput] = []
            text_blocks: list[str] = []
            source_names: list[str] = []
            if file is not None:
                media, text_blocks = await self._extract_attachments([file], limit=1)
                readable_texts = [t for t in text_blocks if not t.startswith("[Hệ thống:")]
                if not media and not readable_texts:
                    reason = text_blocks[0] if text_blocks else ""
                    await interaction.followup.send(
                        "File chưa được hỗ trợ hoặc vượt giới hạn dung lượng "
                        "(ảnh/PDF 10 MB, Word/Excel/PowerPoint 15 MB, âm thanh/video 20 MB, file chữ/code 1 MB)."
                        + (f"\n> {reason}" if reason else ""),
                        ephemeral=True,
                    )
                    return
                text_blocks = readable_texts
                source_names = [file.filename]

            selected_scope = pham_vi.value if pham_vi is not None else "all"
            result = await self._execute_knowledge_command(
                "add",
                content,
                author=str(interaction.user),
                media=media,
                text_blocks=text_blocks,
                source_names=source_names,
                scope=selected_scope,
            )
            for chunk in split_message(result):
                await interaction.followup.send(chunk, ephemeral=True)

        @self.tree.command(
            name="knowledge",
            description="Xem toàn bộ kiến thức bot đã học (chỉ _ngkhoi.9999)",
        )
        async def knowledge_command(interaction: discord.Interaction) -> None:
            if not is_named_knowledge_owner(interaction.user, self.config):
                await interaction.response.send_message(
                    self._owner_only_message(), ephemeral=True
                )
                return

            result = await self._execute_knowledge_command(
                "list", "", author=str(interaction.user)
            )
            chunks = split_message(result)
            await interaction.response.send_message(chunks[0], ephemeral=True)
            for extra in chunks[1:]:
                await interaction.followup.send(extra, ephemeral=True)

        @self.tree.command(
            name="forget",
            description="Xóa một mục kiến thức theo số ID (Role Manager Department hoặc _ngkhoi.9999)",
        )
        @app_commands.describe(target="Số ID kiến thức cần xóa (vd: 1)")
        async def forget_command(interaction: discord.Interaction, target: str) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            await interaction.response.defer(ephemeral=True)
            result = await self._execute_knowledge_command(
                "remove", target, author=str(interaction.user)
            )
            await interaction.followup.send(result, ephemeral=True)

        @self.tree.command(
            name="teachskill",
            description="Dạy kỹ năng/cách xử lý cho bot (tự cô đọng ngắn, lưu riêng không lẫn /teach)",
        )
        @app_commands.describe(
            content="Mô tả kỹ năng, cách trình bày, quy trình xử lý hoặc link mẫu (tùy chọn nếu có file)",
            file="File mẫu (PDF, Word, Excel, PowerPoint, ảnh, âm thanh, video, text) để bot rút ra kỹ năng",
        )
        async def teachskill_command(
            interaction: discord.Interaction,
            content: str = "",
            file: discord.Attachment | None = None,
        ) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            if not content.strip() and file is None:
                await interaction.response.send_message(
                    "Hãy nhập mô tả kỹ năng hoặc đính kèm file mẫu để dạy kỹ năng cho bot nhé.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(ephemeral=True, thinking=True)

            media: list[MediaInput] = []
            text_blocks: list[str] = []
            source_names: list[str] = []
            if file is not None:
                media, text_blocks = await self._extract_attachments([file], limit=1)
                readable_texts = [t for t in text_blocks if not t.startswith("[Hệ thống:")]
                if not media and not readable_texts:
                    reason = text_blocks[0] if text_blocks else ""
                    await interaction.followup.send(
                        "File chưa được hỗ trợ hoặc vượt giới hạn dung lượng "
                        "(ảnh/PDF 10 MB, Word/Excel/PowerPoint 15 MB, âm thanh/video 20 MB, file chữ/code 1 MB)."
                        + (f"\n> {reason}" if reason else ""),
                        ephemeral=True,
                    )
                    return
                text_blocks = readable_texts
                source_names = [file.filename]

            result = await self._execute_skill_command(
                "add",
                content,
                author=str(interaction.user),
                media=media,
                text_blocks=text_blocks,
                source_names=source_names,
            )
            for chunk in split_message(result):
                await interaction.followup.send(chunk, ephemeral=True)

        @self.tree.command(
            name="skills",
            description="Xem toàn bộ kỹ năng xử lý bot đang áp dụng (Manager Department / _ngkhoi.9999)",
        )
        async def skills_command(interaction: discord.Interaction) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            result = await self._execute_skill_command(
                "list", "", author=str(interaction.user)
            )
            chunks = split_message(result)
            await interaction.response.send_message(chunks[0], ephemeral=True)
            for extra in chunks[1:]:
                await interaction.followup.send(extra, ephemeral=True)

        @self.tree.command(
            name="forgetskill",
            description="Xóa một kỹ năng của bot theo số ID (Manager Department / _ngkhoi.9999)",
        )
        @app_commands.describe(target="Số ID kỹ năng cần xóa (vd: 1)")
        async def forgetskill_command(interaction: discord.Interaction, target: str) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            await interaction.response.defer(ephemeral=True)
            result = await self._execute_skill_command(
                "remove", target, author=str(interaction.user)
            )
            await interaction.followup.send(result, ephemeral=True)

        @self.tree.command(
            name="themlenh",
            description="Thêm hoặc cập nhật lệnh game GTA-AE (dùng chung cho Chat AI & /thithu)",
        )
        @app_commands.describe(
            noi_dung="Nhập `/lenh : công dụng` (nhiều lệnh cách nhau bằng `;` hoặc xuống dòng; tùy chọn nếu có ảnh/file)",
            file="Ảnh chụp danh sách lệnh hoặc file văn bản/PDF để bot tự đọc và lưu",
            nhom="Phân nhóm lệnh (tùy chọn)",
        )
        @app_commands.choices(
            nhom=[
                app_commands.Choice(name="Chung / Tiện ích", value="utility"),
                app_commands.Choice(name="Job / Nghề nghiệp", value="job"),
                app_commands.Choice(name="Nhà cửa / Tủ đồ", value="house"),
                app_commands.Choice(name="Xe cộ / Credits", value="vehicle"),
                app_commands.Choice(name="Gangster / Family", value="gangster"),
                app_commands.Choice(name="VIP / Toys / Tài xỉu", value="vip_misc"),
                app_commands.Choice(name="Điện thoại / Biz", value="phone_biz"),
                app_commands.Choice(name="Tương tác / Xã hội", value="social"),
            ]
        )
        async def themlenh_command(
            interaction: discord.Interaction,
            noi_dung: str = "",
            file: discord.Attachment | None = None,
            nhom: app_commands.Choice[str] | None = None,
        ) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            if not noi_dung.strip() and file is None:
                await interaction.response.send_message(
                    "Hãy nhập lệnh dạng `/tenlenh : công dụng` hoặc đính kèm ảnh chụp danh sách lệnh nhé.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(ephemeral=True, thinking=True)

            media: list[MediaInput] = []
            text_blocks: list[str] = []
            if file is not None:
                media, text_blocks = await self._extract_attachments([file], limit=1)
                readable_texts = [t for t in text_blocks if not t.startswith("[Hệ thống:")]
                if not media and not readable_texts:
                    reason = text_blocks[0] if text_blocks else ""
                    await interaction.followup.send(
                        "File chưa được hỗ trợ hoặc vượt giới hạn dung lượng."
                        + (f"\n> {reason}" if reason else ""),
                        ephemeral=True,
                    )
                    return
                text_blocks = readable_texts

            result = await self._execute_game_command_action(
                "add",
                noi_dung,
                author=str(interaction.user),
                category=nhom.value if nhom is not None else "custom",
                media=media,
                text_blocks=text_blocks,
            )
            for chunk in split_message(result):
                await interaction.followup.send(chunk, ephemeral=True)

        @self.tree.command(
            name="dslenh",
            description="Xem các lệnh game đã thêm hoặc tra cứu lệnh trong kho GTA-AE",
        )
        @app_commands.describe(
            bo_loc="Từ khóa tìm nhanh trong toàn bộ lệnh game (bỏ trống để xem các lệnh bạn đã thêm)"
        )
        async def dslenh_command(
            interaction: discord.Interaction,
            bo_loc: str = "",
        ) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            result = await self._execute_game_command_action(
                "list", bo_loc, author=str(interaction.user)
            )
            chunks = split_message(result)
            await interaction.response.send_message(chunks[0], ephemeral=True)
            for extra in chunks[1:]:
                await interaction.followup.send(extra, ephemeral=True)

        @self.tree.command(
            name="xoalenh",
            description="Xóa lệnh đã thêm hoặc ẩn lệnh mặc định khỏi Chat AI và /thithu",
        )
        @app_commands.describe(lenh="Tên lệnh cần xóa/ẩn (vd: /testcmd hoặc testcmd)")
        async def xoalenh_command(
            interaction: discord.Interaction,
            lenh: str,
        ) -> None:
            if not is_knowledge_manager(interaction.user, self.config):
                await interaction.response.send_message(
                    self._permission_denied_message(), ephemeral=True
                )
                return

            await interaction.response.defer(ephemeral=True)
            result = await self._execute_game_command_action(
                "remove", lenh, author=str(interaction.user)
            )
            await interaction.followup.send(result, ephemeral=True)

        @self.tree.command(name="reset", description="Xóa ngữ cảnh hội thoại AI của bạn ở kênh này")
        async def reset_command(interaction: discord.Interaction) -> None:
            session_key = make_session_key(interaction.channel_id or 0, interaction.user.id)
            cleared = self.ai_service.reset_session(session_key)
            if cleared:
                await interaction.response.send_message(
                    "Đã xóa trí nhớ hội thoại AI của bạn trong kênh này.",
                    ephemeral=True,
                )
            else:
                await interaction.response.send_message(
                    "Hiện chưa có hội thoại nào được lưu trong kênh này.",
                    ephemeral=True,
                )

        @self.tree.command(
            name="sukien",
            description="Bật, tắt hoặc reset bảng xếp hạng sự kiện (Role Manager Department / Người quản lí)",
        )
        @app_commands.describe(
            trang_thai="Chọn bat để mở sự kiện 3 ngày, tat để đóng, hoặc reset để xóa sạch bảng xếp hạng"
        )
        @app_commands.choices(
            trang_thai=[
                app_commands.Choice(name="bat (Mở sự kiện 3 ngày)", value="bat"),
                app_commands.Choice(name="tat (Đóng sự kiện)", value="tat"),
                app_commands.Choice(name="reset (Xóa sạch bảng xếp hạng làm lại)", value="reset"),
            ]
        )
        async def sukien_command(
            interaction: discord.Interaction,
            trang_thai: app_commands.Choice[str],
        ) -> None:
            if not self.is_event_manager(interaction.user):
                await interaction.response.send_message(
                    "Chỉ Role **Manager Department** hoặc **Người quản lí** mới có quyền sử dụng `/sukien`.",
                    ephemeral=True,
                )
                return

            if trang_thai.value == "bat":
                await interaction.response.defer(ephemeral=True)
                started_at, ends_at = await self.event_store.start_event()
                event_channel = await _fetch_text_channel(self, self.config.event_channel_id)
                if event_channel is None:
                    await interaction.followup.send(
                        "Không tìm thấy kênh `│《⛳》ɴʜᴀ̣̂ɴ-ɴᴠ-ꜱᴜ̛̣-ᴋɪᴇ̣̂ɴ`. Hãy kiểm tra lại quyền bot hoặc `EVENT_CHANNEL_ID`.",
                        ephemeral=True,
                    )
                    return

                announcement = format_event_announcement(started_at, ends_at)
                await event_channel.send(content=announcement, view=EventPanelView(self))
                await interaction.followup.send(
                    "### ✅ Đã mở sự kiện thành công\n"
                    f"> **Thời hạn:** Đến `{ends_at.strftime('00H00 %d/%m/%Y')}` *(3 ngày)*\n"
                    f"> **Kênh đăng tải:** <#{event_channel.id}>",
                    ephemeral=True,
                )
                return

            if trang_thai.value == "reset":
                self._pending_event_reset[(interaction.channel_id or 0, interaction.user.id)] = (
                    time.monotonic() + 60.0
                )
                await interaction.response.send_message(
                    "### ⚠️ Xác nhận xóa sạch bảng xếp hạng sự kiện\n"
                    "> Thao tác này sẽ **xóa toàn bộ điểm thi đua** của tất cả thành viên để làm lại từ đầu.\n"
                    "> Nếu chắc chắn, hãy nhắn **`RESET`** ngay tại kênh này trong vòng **60 giây**.",
                )
                return

            # trang_thai.value == "tat"
            self._pending_event_close[(interaction.channel_id or 0, interaction.user.id)] = (
                time.monotonic() + 60.0
            )
            await interaction.response.send_message(
                "### ⚠️ Xác nhận đóng sự kiện\n"
                "> Bạn chắc chắn muốn đóng sự kiện và đã trao quà đầy đủ chưa?\n"
                "> Nếu đã sẵn sàng, hãy nhắn **`DONE`** ngay tại kênh này trong vòng **60 giây**.\n"
                "-# Sau khi xác nhận, bot sẽ xóa dữ liệu phần thưởng của đợt này và giữ nguyên toàn bộ Điểm thi đua.",
            )

        @self.tree.command(
            name="nopanh",
            description="Nộp ảnh bằng chứng nhiệm vụ (tối đa 10 ảnh/lần, dùng nhiều lần để nộp không giới hạn)",
        )
        @app_commands.describe(
            anh="Ảnh bằng chứng 1 (bắt buộc — rõ nét, có ngày/giờ/năm)",
            anh_2="Ảnh bằng chứng 2 (tùy chọn)",
            anh_3="Ảnh bằng chứng 3 (tùy chọn)",
            anh_4="Ảnh bằng chứng 4 (tùy chọn)",
            anh_5="Ảnh bằng chứng 5 (tùy chọn)",
            anh_6="Ảnh bằng chứng 6 (tùy chọn)",
            anh_7="Ảnh bằng chứng 7 (tùy chọn)",
            anh_8="Ảnh bằng chứng 8 (tùy chọn)",
            anh_9="Ảnh bằng chứng 9 (tùy chọn)",
            anh_10="Ảnh bằng chứng 10 (tùy chọn)",
        )
        async def nopanh_command(
            interaction: discord.Interaction,
            anh: discord.Attachment,
            anh_2: discord.Attachment | None = None,
            anh_3: discord.Attachment | None = None,
            anh_4: discord.Attachment | None = None,
            anh_5: discord.Attachment | None = None,
            anh_6: discord.Attachment | None = None,
            anh_7: discord.Attachment | None = None,
            anh_8: discord.Attachment | None = None,
            anh_9: discord.Attachment | None = None,
            anh_10: discord.Attachment | None = None,
        ) -> None:
            target_id = self._event_supplement_targets.get(interaction.user.id)
            mission = None
            if target_id is not None:
                cand = self.event_store.find_mission_by_id(target_id)
                if cand is not None and cand.user_id == interaction.user.id and cand.status == "rejected":
                    mission = cand
                else:
                    self._event_supplement_targets.pop(interaction.user.id, None)

            if mission is None:
                mission = self.event_store.get_active_mission(interaction.user.id)

            if mission is None or mission.status not in ("accepted", "rejected"):
                await interaction.response.send_message(
                    "Bạn hiện không có nhiệm vụ nào đang làm hoặc cần bổ sung ảnh. Hãy nhận & bấm **XÁC NHẬN** nhiệm vụ trước nhé!",
                    ephemeral=True,
                )
                return
            if mission.mission_id in self._event_processing_missions:
                await interaction.response.send_message(
                    "Đơn nhiệm vụ của bạn đang được xử lý, vui lòng thử lại sau vài giây.",
                    ephemeral=True,
                )
                return

            attachments = [
                a
                for a in (anh, anh_2, anh_3, anh_4, anh_5, anh_6, anh_7, anh_8, anh_9, anh_10)
                if a is not None
            ]
            invalid_files = [
                a.filename for a in attachments if not resolve_image_mime_type(a.content_type, a.filename)
            ]
            if invalid_files:
                bad_list = ", ".join(f"`{name}`" for name in invalid_files)
                await interaction.response.send_message(
                    f"Các file sau không phải ảnh hợp lệ: {bad_list}. Hãy chọn ảnh `PNG`, `JPG`, `WEBP` hoặc `GIF` nhé.",
                    ephemeral=True,
                )
                return

            self._event_processing_missions.add(mission.mission_id)
            try:
                await interaction.response.defer(ephemeral=True, thinking=True)
                valid_urls = [a.url for a in attachments]
                updated = await self.event_store.submit_proofs(
                    interaction.user.id,
                    valid_urls,
                    mission_id=mission.mission_id,
                )
                if updated is None:
                    await interaction.followup.send(
                        "Không thể cập nhật bằng chứng cho nhiệm vụ hiện tại.", ephemeral=True
                    )
                    return

                status_in_log = (
                    "Không duyệt / Bổ sung (đang bổ sung ảnh — chờ DONE)"
                    if updated.status == "rejected"
                    else "Đã nhận và đang làm (đã nộp ảnh — chờ DONE)"
                )
                await _sync_proof_log_messages(self, updated, status_in_log, view=None)

                done_view = MissionDecisionView(
                    self, updated.mission_id, confirmed=True, allow_cancel=False
                )
                await interaction.followup.send(
                    "### 📎 Đã thêm ảnh bằng chứng\n"
                    f"> **Thành viên:** `{updated.character_name}` · **Mã đơn:** `{updated.mission_id}`\n"
                    f"> **Vừa nộp:** **{len(valid_urls)} ảnh** · **Tổng cộng:** **{len(updated.proof_urls)} ảnh**\n"
                    "> **Bước tiếp theo:** Nếu đã nộp đủ ảnh, hãy bấm **`✅ XÁC NHẬN DONE`** bên dưới để gửi duyệt và **mở khóa nhận ngay nhiệm vụ mới**!\n"
                    "-# Nếu còn thiếu ảnh, bạn cứ gọi tiếp `/nopanh` trước khi bấm **XÁC NHẬN DONE**.",
                    view=done_view,
                    ephemeral=True,
                )
            finally:
                self._event_processing_missions.discard(mission.mission_id)

        @self.tree.command(
            name="setdiem",
            description="Cộng hoặc trừ điểm thi đua sự kiện của một thành viên (ẩn thông báo, chỉ Quản lí)",
        )
        @app_commands.describe(
            loai="Chọn tru (trừ điểm) hoặc cong (cộng điểm)",
            ten="Tên nhân vật cần chỉnh điểm (ví dụ: Vo_Quang_Tien)",
            so_diem="Số điểm muốn cộng hoặc trừ (ví dụ: 0.5, 2, 6)",
        )
        @app_commands.choices(
            loai=[
                app_commands.Choice(name="tru (Trừ điểm)", value="tru"),
                app_commands.Choice(name="cong (Cộng điểm)", value="cong"),
            ]
        )
        async def setdiem_command(
            interaction: discord.Interaction,
            loai: app_commands.Choice[str],
            ten: str,
            so_diem: app_commands.Range[float, 0.1, 1000.0],
        ) -> None:
            if not self.is_event_manager(interaction.user):
                await interaction.response.send_message(
                    "Chỉ Role **Manager Department** hoặc **Người quản lí** mới có quyền sử dụng lệnh `/setdiem`.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(ephemeral=True)
            is_add = loai.value == "cong"
            delta = float(so_diem) if is_add else -float(so_diem)
            result = await self.event_store.adjust_player_points(
                ten, delta, create_if_missing=is_add
            )
            if result is None:
                await interaction.followup.send(
                    f"Không tìm thấy thành viên **`{ten.strip()}`** trong danh sách điểm thi đua.",
                    ephemeral=True,
                )
                return

            player, old_pts, new_pts = result
            amount_str = format_points(float(so_diem))
            action_str = f"cộng **`+{amount_str}`**" if is_add else f"trừ **`-{amount_str}`**"
            await interaction.followup.send(
                f"✅ Đã {action_str} điểm cho **`{player.name}`** "
                f"(`{format_points(old_pts)}` → **`{format_points(new_pts)} điểm`**).",
                ephemeral=True,
            )

        @setdiem_command.autocomplete("ten")
        async def setdiem_player_autocomplete(
            _interaction: discord.Interaction,
            current: str,
        ) -> list[app_commands.Choice[str]]:
            query = current.strip().lower()
            choices: list[app_commands.Choice[str]] = []
            seen: set[str] = set()
            for player in self.event_store.get_leaderboard():
                key = player.name.lower()
                if key in seen:
                    continue
                if not query or query in key:
                    seen.add(key)
                    label = f"{player.name} ({format_points(player.points)} điểm)"
                    choices.append(app_commands.Choice(name=label[:100], value=player.name))
                if len(choices) >= 25:
                    return choices
            for roster_name in self.event_store.staff_roster:
                key = roster_name.lower()
                if key in seen:
                    continue
                if not query or query in key:
                    seen.add(key)
                    choices.append(app_commands.Choice(name=f"{roster_name} (0 điểm)"[:100], value=roster_name))
                if len(choices) >= 25:
                    break
            return choices

        @self.tree.command(
            name="xemnhiemvu",
            description="Xem trạng thái các nhiệm vụ hôm nay, số điểm hiện có và ảnh đã nộp",
        )
        async def xemnhiemvu_command(interaction: discord.Interaction) -> None:
            user_id = interaction.user.id
            store = self.event_store
            today_missions = store.get_today_user_missions(user_id)

            char_name = store.get_user_character_name(user_id)
            if not char_name:
                char_name = store.match_roster_name(
                    getattr(interaction.user, "display_name", "") or "",
                    getattr(interaction.user, "name", "") or "",
                )
            if not char_name and today_missions:
                char_name = today_missions[0]["character_name"]

            points = store.get_player_points(char_name) if char_name else 0.0
            vn_tz = timezone(timedelta(hours=7))
            today_label = datetime.now(vn_tz).strftime("%d/%m/%Y")

            header_lines = [
                f"## 📋 NHIỆM VỤ TRONG NGÀY (`{today_label}`)",
                f"> **Thành viên:** `{char_name or interaction.user.display_name}` · **Điểm thi đua:** **`{format_points(points)} điểm`**",
            ]

            if not today_missions:
                header_lines.append("")
                header_lines.append(
                    "Hiện hôm nay bạn **chưa nhận nhiệm vụ nào** *(danh sách tự động làm mới vào `00:00` mỗi ngày)*."
                )
                await interaction.response.send_message("\n".join(header_lines), ephemeral=True)
                return

            header_lines.append("")
            header_lines.append("### 📌 Danh sách đơn hôm nay")

            for idx, item in enumerate(today_missions[:25], 1):
                tier_label = {
                    "easy": "Nhiệm vụ Dễ",
                    "hard": "Nhiệm vụ Khó",
                    "super_hard": "Nhiệm vụ Siêu khó",
                }.get(item["tier"], item["tier"])
                status_text = MISSION_STATUS_LABELS.get(item["status"], item["status"])
                try:
                    recv_time = (
                        datetime.fromisoformat(item["created_at_iso"])
                        .astimezone(vn_tz)
                        .strftime("%H:%M")
                    )
                except (ValueError, KeyError):
                    recv_time = "--:--"
                header_lines.append(
                    f"`#{idx}` · `{recv_time}` · **{tier_label}** — **{status_text}**"
                )

            header_lines.append(
                "\n-# Bấm nút bên dưới để xem chi tiết nhiệm vụ & ảnh đã nộp · Tự xóa khi qua ngày mới."
            )

            view = MissionInspectView(self, today_missions[:25])
            await interaction.response.send_message(
                "\n".join(header_lines),
                view=view,
                ephemeral=True,
            )

        @self.tree.command(
            name="xemtop",
            description="Xem bảng xếp hạng điểm thi đua và số nhiệm vụ Dễ / Khó / Siêu khó",
        )
        async def xemtop_command(interaction: discord.Interaction) -> None:
            leaderboard = self.event_store.get_leaderboard()
            if not leaderboard:
                await interaction.response.send_message(
                    "Chưa có thành viên nào có điểm thi đua sự kiện.", ephemeral=True
                )
                return

            lines = []
            for rank, player in enumerate(leaderboard[:25], 1):
                medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"`#{rank}`")
                lines.append(
                    f"{medal} **{player.name}** — **`{format_points(player.points)} điểm`**\n"
                    f"-# Dễ: {player.easy_count} · Khó: {player.hard_count} · Siêu khó: {player.super_hard_count}"
                )
            embed = discord.Embed(
                title="🏆 BẢNG XẾP HẠNG ĐIỂM THI ĐUA SỰ KIỆN",
                description="\n".join(lines),
                color=discord.Color.gold(),
                timestamp=datetime.now(timezone.utc),
            )
            embed.set_footer(
                text=f"Hiển thị Top {min(len(leaderboard), 25)} / {len(leaderboard)} thành viên · Tự động xóa sau 20 giây"
            )
            await interaction.response.send_message(embed=embed, delete_after=20.0)

        @self.tree.command(
            name="phanthuong",
            description="Xem toàn bộ phần thưởng các thành viên đã đạt được trong sự kiện",
        )
        async def phanthuong_command(interaction: discord.Interaction) -> None:
            rewarded = self.event_store.get_rewards_summary()
            if not rewarded:
                await interaction.response.send_message(
                    "Hiện chưa có phần thưởng nào được ghi nhận trong sự kiện.", ephemeral=True
                )
                return

            lines = []
            for player in rewarded:
                reward_counts: dict[str, int] = {}
                for item in player.rewards:
                    reward_counts[item] = reward_counts.get(item, 0) + 1
                reward_str = ", ".join(
                    f"{name} x{cnt}" if cnt > 1 else name
                    for name, cnt in reward_counts.items()
                )
                lines.append(
                    f"- **{player.name}** (`{format_points(player.points)} điểm`): {reward_str}"
                )

            full_text = (
                "## 🎁 DANH SÁCH PHẦN THƯỞNG SỰ KIỆN\n"
                + "\n".join(lines)
                + f"\n\n-# Tổng cộng {len(rewarded)} thành viên có phần thưởng trong đợt sự kiện này."
            )
            chunks = split_message(full_text)
            await interaction.response.send_message(chunks[0])
            for extra in chunks[1:]:
                await interaction.followup.send(extra)

        @self.tree.command(
            name="trogiupsukien",
            description="Xem hướng dẫn các lệnh sự kiện",
        )
        async def trogiupsukien_command(interaction: discord.Interaction) -> None:
            event_ch = (
                f"<#{self.config.event_channel_id}>"
                if self.config.event_channel_id
                else "`#nhan-nv-su-kien`"
            )
            result_ch = (
                f"<#{self.config.event_result_channel_id}>"
                if self.config.event_result_channel_id
                else "`#khu-vuc-su-kien`"
            )
            log_ch = (
                f"<#{self.config.event_log_channel_id}>"
                if self.config.event_log_channel_id
                else "`#log-ai`"
            )

            embed = discord.Embed(
                title="📖 HƯỚNG DẪN SỰ KIỆN",
                description=(
                    f"Nhận nhiệm vụ tại {event_ch} · Xem kết quả tại {result_ch}.\n"
                    "• **Dễ** *(3–5p)*: `+0.5 điểm` · **Khó** *(30–45p)*: `+2 điểm` · **Siêu khó** *(1–2 tiếng)*: `+6 điểm`"
                ),
                color=discord.Color.blurple(),
            )
            embed.add_field(
                name="🎯 Các lệnh cơ bản",
                value=(
                    "`/nopanh` — Gửi ảnh bằng chứng hoàn thành nhiệm vụ.\n"
                    "`/xemnhiemvu` — Xem các nhiệm vụ bạn đã nhận trong ngày, số điểm hiện có và ảnh đã nộp.\n"
                    "`/xemtop` — Xem bảng xếp hạng điểm thi đua.\n"
                    "`/trogiupsukien` — Xem lại hướng dẫn này."
                ),
                inline=False,
            )
            embed.add_field(
                name="💡 Lưu ý",
                value=(
                    "• Làm xong, nộp ảnh và bấm **XÁC NHẬN DONE** là có thể nhận tiếp nhiệm vụ mới ngay.\n"
                    "• Nếu tự hủy nhiệm vụ sẽ phải đợi **5 phút** mới nhận được nhiệm vụ mới."
                ),
                inline=False,
            )

            if self.is_event_manager(interaction.user):
                embed.add_field(
                    name="🛡️ Lệnh dành cho Quản lí",
                    value=(
                        "`/sukien bat` — Mở sự kiện 3 ngày.\n"
                        "`/sukien tat` — Đóng sự kiện *(nhắn `DONE` để xác nhận, giữ lại điểm)*.\n"
                        "`/sukien reset` — Xóa bảng xếp hạng để làm lại từ đầu *(nhắn `RESET` để xác nhận)*.\n"
                        "`/setdiem` — Cộng hoặc trừ điểm thi đua của 1 thành viên *(ẩn thông báo)*.\n"
                        f"• Duyệt đơn tại {log_ch} bằng 3 nút **DUYỆT**, **KHÔNG DUYỆT / BỔ SUNG**, **HỦY NHIỆM VỤ**."
                    ),
                    inline=False,
                )

            await interaction.response.send_message(embed=embed, ephemeral=True)

        @self.tree.command(name="help", description="Xem danh sách lệnh và cách trò chuyện với bot")
        async def help_command(interaction: discord.Interaction) -> None:
            embed = discord.Embed(
                title="BOT CHAT GAE AI 1.2",
                description="Bot hỗ trợ **Slash Commands**, **xem ảnh**, **cập nhật kiến thức** và **chat trực tiếp với Gemini AI**.",
                color=discord.Color.green(),
            )
            embed.add_field(
                name="LỆNH SỬ DỤNG",
                value=(
                    "`/ping` — Kiểm tra độ trễ\n"
                    "`/info` — Xem thông tin & uptime\n"
                    "`/help` — Xem hướng dẫn này"
                ),
                inline=False,
            )
            embed.add_field(
                name=f"HUẤN LUYỆN AI CHAT (Role `{self.config.manager_role_name}` hoặc `_ngkhoi.9999`)",
                value=(
                    "`/teach <nội dung>` — Dạy kiến thức/dữ liệu mới cho bot\n"
                    "`/knowledge` — Xem các kiến thức bot đang nhớ (chỉ `_ngkhoi.9999`)\n"
                    "`/forget <id>` — Xóa một mục kiến thức theo ID\n"
                    "`/teachskill <quy tắc>` — Dạy kỹ năng/cách xử lý cho bot\n"
                    "`/skills` — Xem danh sách kỹ năng bot đang áp dụng\n"
                    "`/forgetskill <id>` — Xóa một kỹ năng theo ID"
                ),
                inline=False,
            )
            await interaction.response.send_message(embed=embed, ephemeral=True)
