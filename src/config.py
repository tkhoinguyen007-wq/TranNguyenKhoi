"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_SYSTEM_INSTRUCTION = (
    "Bạn là một trợ lý AI thân thiện, hữu ích trong server Discord. "
    "Hãy trả lời rõ ràng, tự nhiên và súc tích bằng ngôn ngữ của người dùng."
)


@dataclass(frozen=True)
class BotConfig:
    """Configuration values required to run the Discord bot and health server."""

    discord_token: str
    gemini_api_key: str | None
    gemini_model: str
    fallback_model: str | None
    thinking_level: str | None
    system_instruction: str
    guild_id: int | None
    port: int
    ai_chat_channel_id: int | None = 1573406966771097700
    extra_ai_chat_channel_ids: tuple[int, ...] = ()
    knowledge_channel_id: int | None = 1572937441453539338
    event_channel_id: int | None = 1583904243142754416
    event_result_channel_id: int | None = 1586639651832336516
    event_log_channel_id: int | None = 1583905468873703704
    exam_channel_id: int | None = 1587169679833698396
    exam_category_id: int | None = 1587539500362367106
    exam_category_name: str = "PHÒNG MÔ PHỔNG"
    ticket_interview_category_id: int | None = 911806670483624017
    ticket_interview_category_name: str = "Khu Vực Phỏng Vấn"
    ticket_complaint_category_id: int | None = 989166041739452447
    ticket_complaint_category_name: str = "Member"
    staff_roster_channel_id: int | None = 911559626942742528
    rename_channel_id: int | None = 1094841576049619024
    resign_channel_id: int | None = 867968143207837727
    manager_role_name: str = "Manager Department"
    manager_usernames: tuple[str, ...] = ("_ngkhoi.9999",)
    trusted_knowledge_bots: tuple[str, ...] = ("staff bot#3766", "1572692030079893544")
    knowledge_file: Path = Path("data/knowledge.json")
    skill_file: Path = Path("data/skills.json")
    command_file: Path = Path("data/commands.json")
    event_file: Path = Path("data/events.json")
    api_usage_file: Path = Path("data/api_usage.json")
    knowledge_gist_id: str | None = None
    knowledge_github_token: str | None = None
    gemini_display_model: str = "Gemini Helium"
    gemini_display_fallback_model: str = "Gemini 3.5 Flash"
    secondary_fallback_model: str | None = None
    primary_timeout: float = 15.0
    openai_api_key: str | None = None
    openai_exam_model: str = "gpt-6-luna"
    openai_exam_fallback_model: str | None = "gpt-5.4-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_exam_timeout: float = 45.0
    api_rpd_limit: int = 500
    api_rpm_limit: int = 15
    api_tpm_limit: int = 250_000

    @property
    def all_ai_chat_channel_ids(self) -> tuple[int, ...]:
        """Return ordered deduplicated AI auto-reply channel IDs."""
        result: list[int] = []
        seen: set[int] = set()
        if self.ai_chat_channel_id is not None:
            result.append(self.ai_chat_channel_id)
            seen.add(self.ai_chat_channel_id)
        for cid in self.extra_ai_chat_channel_ids:
            if cid not in seen:
                seen.add(cid)
                result.append(cid)
        return tuple(result)

    @property
    def all_fallback_models(self) -> tuple[str, ...]:
        """Return ordered deduplicated fallback models (excluding the primary model)."""
        result: list[str] = []
        seen: set[str] = {self.gemini_model}
        for raw in (self.fallback_model, self.secondary_fallback_model):
            if not raw:
                continue
            for part in raw.split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    result.append(cleaned)
        return tuple(result)

    @classmethod
    def from_env(cls) -> "BotConfig":
        """Load configuration from `.env` and process environment variables."""
        load_dotenv()

        discord_token = os.getenv("DISCORD_TOKEN", "").strip()
        gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        gemini_model = (
            os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        )
        fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip() or None
        raw_secondary_fallback = os.getenv("GEMINI_FALLBACK_MODEL_2", "").strip()
        secondary_fallback_model = (
            None if raw_secondary_fallback.lower() in ("", "none", "off") else raw_secondary_fallback
        )
        gemini_display_model = (
            os.getenv("GEMINI_DISPLAY_MODEL", "Gemini Helium").strip() or "Gemini Helium"
        )
        gemini_display_fallback_model = (
            os.getenv("GEMINI_DISPLAY_FALLBACK_MODEL", "Gemini 3.5 Flash").strip()
            or "Gemini 3.5 Flash"
        )

        raw_thinking = os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower()
        thinking_level = None if raw_thinking in ("", "none", "default") else raw_thinking

        raw_primary_timeout = os.getenv("GEMINI_PRIMARY_TIMEOUT", "15").strip()
        try:
            primary_timeout = float(raw_primary_timeout) if raw_primary_timeout else 15.0
        except ValueError as exc:
            raise ValueError("GEMINI_PRIMARY_TIMEOUT must be a valid number.") from exc

        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip() or None
        openai_exam_model = (
            os.getenv("OPENAI_EXAM_MODEL", "gpt-6-luna").strip() or "gpt-6-luna"
        )
        raw_openai_fallback = os.getenv("OPENAI_EXAM_FALLBACK_MODEL", "gpt-5.4-mini").strip()
        openai_exam_fallback_model = (
            None
            if raw_openai_fallback.lower() in ("", "none", "off")
            else raw_openai_fallback
        )
        openai_base_url = (
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
            or "https://api.openai.com/v1"
        )
        raw_openai_timeout = os.getenv("OPENAI_EXAM_TIMEOUT", "45").strip()
        try:
            openai_exam_timeout = float(raw_openai_timeout) if raw_openai_timeout else 45.0
        except ValueError as exc:
            raise ValueError("OPENAI_EXAM_TIMEOUT must be a valid number.") from exc

        def _parse_positive_int(env_name: str, default_value: int) -> int:
            raw_val = os.getenv(env_name, str(default_value)).strip()
            if not raw_val:
                return default_value
            try:
                parsed = int(raw_val)
            except ValueError as exc:
                raise ValueError(f"{env_name} must be a valid integer.") from exc
            return max(1, parsed)

        api_rpd_limit = _parse_positive_int("API_RPD_LIMIT", 500)
        api_rpm_limit = _parse_positive_int("API_RPM_LIMIT", 15)
        api_tpm_limit = _parse_positive_int("API_TPM_LIMIT", 250_000)

        system_instruction = (
            os.getenv("BOT_SYSTEM_INSTRUCTION", DEFAULT_SYSTEM_INSTRUCTION).strip()
            or DEFAULT_SYSTEM_INSTRUCTION
        )

        raw_guild_id = os.getenv("DISCORD_GUILD_ID", "").strip()
        guild_id: int | None = None
        if raw_guild_id:
            try:
                guild_id = int(raw_guild_id)
            except ValueError as exc:
                raise ValueError("DISCORD_GUILD_ID must be a numeric Discord server ID.") from exc

        raw_port = os.getenv("PORT", "8080").strip()
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ValueError("PORT must be a valid integer.") from exc

        raw_chat_channel = os.getenv(
            "AI_CHAT_CHANNEL_ID", "1573406966771097700,1587169679833698396"
        ).strip()
        ai_chat_channel_id: int | None = None
        extra_ai_chat_channel_ids: tuple[int, ...] = ()
        if raw_chat_channel and raw_chat_channel.lower() not in ("none", "off", "0"):
            parsed_chat_ids: list[int] = []
            for part in raw_chat_channel.split(","):
                cleaned_id = part.strip()
                if not cleaned_id or cleaned_id.lower() in ("none", "off", "0"):
                    continue
                try:
                    cid = int(cleaned_id)
                except ValueError as exc:
                    raise ValueError(
                        "AI_CHAT_CHANNEL_ID must be numeric Discord channel ID(s)."
                    ) from exc
                if cid not in parsed_chat_ids:
                    parsed_chat_ids.append(cid)
            if parsed_chat_ids:
                ai_chat_channel_id = parsed_chat_ids[0]
                extra_ai_chat_channel_ids = tuple(parsed_chat_ids[1:])

        raw_knowledge_channel = os.getenv("KNOWLEDGE_CHANNEL_ID", "1572937441453539338").strip()
        knowledge_channel_id: int | None = None
        if raw_knowledge_channel and raw_knowledge_channel.lower() not in ("none", "off", "0"):
            try:
                knowledge_channel_id = int(raw_knowledge_channel)
            except ValueError as exc:
                raise ValueError("KNOWLEDGE_CHANNEL_ID must be a numeric Discord channel ID.") from exc

        raw_event_channel = os.getenv("EVENT_CHANNEL_ID", "1583904243142754416").strip()
        event_channel_id: int | None = None
        if raw_event_channel and raw_event_channel.lower() not in ("none", "off", "0"):
            try:
                event_channel_id = int(raw_event_channel)
            except ValueError as exc:
                raise ValueError("EVENT_CHANNEL_ID must be a numeric Discord channel ID.") from exc

        raw_event_result_channel = os.getenv(
            "EVENT_RESULT_CHANNEL_ID", "1586639651832336516"
        ).strip()
        event_result_channel_id: int | None = None
        if raw_event_result_channel and raw_event_result_channel.lower() not in ("none", "off", "0"):
            try:
                event_result_channel_id = int(raw_event_result_channel)
            except ValueError as exc:
                raise ValueError(
                    "EVENT_RESULT_CHANNEL_ID must be a numeric Discord channel ID."
                ) from exc

        raw_event_log_channel = os.getenv("EVENT_LOG_CHANNEL_ID", "1583905468873703704").strip()
        event_log_channel_id: int | None = None
        if raw_event_log_channel and raw_event_log_channel.lower() not in ("none", "off", "0"):
            try:
                event_log_channel_id = int(raw_event_log_channel)
            except ValueError as exc:
                raise ValueError("EVENT_LOG_CHANNEL_ID must be a numeric Discord channel ID.") from exc

        raw_exam_channel = os.getenv("EXAM_CHANNEL_ID", "1587169679833698396").strip()
        exam_channel_id: int | None = None
        if raw_exam_channel and raw_exam_channel.lower() not in ("none", "off", "0"):
            try:
                exam_channel_id = int(raw_exam_channel)
            except ValueError as exc:
                raise ValueError("EXAM_CHANNEL_ID must be a numeric Discord channel ID.") from exc

        raw_exam_category = os.getenv("EXAM_CATEGORY_ID", "1587539500362367106").strip()
        exam_category_id: int | None = None
        if raw_exam_category and raw_exam_category.lower() not in ("none", "off", "0"):
            try:
                exam_category_id = int(raw_exam_category)
            except ValueError as exc:
                raise ValueError("EXAM_CATEGORY_ID must be a numeric Discord channel ID.") from exc

        exam_category_name = (
            os.getenv("EXAM_CATEGORY_NAME", "PHÒNG MÔ PHỔNG").strip() or "PHÒNG MÔ PHỔNG"
        )

        raw_interview_category = os.getenv(
            "TICKET_INTERVIEW_CATEGORY_ID", "911806670483624017"
        ).strip()
        ticket_interview_category_id: int | None = None
        if raw_interview_category and raw_interview_category.lower() not in ("none", "off", "0"):
            try:
                ticket_interview_category_id = int(raw_interview_category)
            except ValueError as exc:
                raise ValueError(
                    "TICKET_INTERVIEW_CATEGORY_ID must be a numeric Discord category ID."
                ) from exc
        ticket_interview_category_name = (
            os.getenv("TICKET_INTERVIEW_CATEGORY_NAME", "Khu Vực Phỏng Vấn").strip()
            or "Khu Vực Phỏng Vấn"
        )

        raw_complaint_category = os.getenv(
            "TICKET_COMPLAINT_CATEGORY_ID", "989166041739452447"
        ).strip()
        ticket_complaint_category_id: int | None = None
        if raw_complaint_category and raw_complaint_category.lower() not in ("none", "off", "0"):
            try:
                ticket_complaint_category_id = int(raw_complaint_category)
            except ValueError as exc:
                raise ValueError(
                    "TICKET_COMPLAINT_CATEGORY_ID must be a numeric Discord category ID."
                ) from exc
        ticket_complaint_category_name = (
            os.getenv("TICKET_COMPLAINT_CATEGORY_NAME", "Member").strip() or "Member"
        )

        raw_staff_roster_channel = os.getenv("STAFF_ROSTER_CHANNEL_ID", "911559626942742528").strip()
        staff_roster_channel_id: int | None = None
        if raw_staff_roster_channel and raw_staff_roster_channel.lower() not in ("none", "off", "0"):
            try:
                staff_roster_channel_id = int(raw_staff_roster_channel)
            except ValueError as exc:
                raise ValueError(
                    "STAFF_ROSTER_CHANNEL_ID must be a numeric Discord channel ID."
                ) from exc

        raw_rename_channel = os.getenv("RENAME_CHANNEL_ID", "1094841576049619024").strip()
        rename_channel_id: int | None = None
        if raw_rename_channel and raw_rename_channel.lower() not in ("none", "off", "0"):
            try:
                rename_channel_id = int(raw_rename_channel)
            except ValueError as exc:
                raise ValueError("RENAME_CHANNEL_ID must be a numeric Discord channel ID.") from exc

        raw_resign_channel = os.getenv("RESIGN_CHANNEL_ID", "867968143207837727").strip()
        resign_channel_id: int | None = None
        if raw_resign_channel and raw_resign_channel.lower() not in ("none", "off", "0"):
            try:
                resign_channel_id = int(raw_resign_channel)
            except ValueError as exc:
                raise ValueError("RESIGN_CHANNEL_ID must be a numeric Discord channel ID.") from exc

        manager_role_name = (
            os.getenv("MANAGER_ROLE_NAME", "Manager Department").strip() or "Manager Department"
        )
        raw_managers = os.getenv("KNOWLEDGE_MANAGER_USERNAMES", "_ngkhoi.9999").strip()
        manager_usernames = tuple(
            name.strip().lower() for name in raw_managers.split(",") if name.strip()
        )
        raw_trusted_bots = os.getenv(
            "TRUSTED_KNOWLEDGE_BOTS", "STAFF BOT#3766,1572692030079893544"
        ).strip()
        trusted_knowledge_bots = tuple(
            bot.strip().lower() for bot in raw_trusted_bots.split(",") if bot.strip()
        )

        knowledge_file = Path(
            os.getenv("KNOWLEDGE_FILE", "data/knowledge.json").strip() or "data/knowledge.json"
        )
        skill_file = Path(
            os.getenv("SKILL_FILE", "data/skills.json").strip() or "data/skills.json"
        )
        command_file = Path(
            os.getenv("GAME_COMMAND_FILE", "data/commands.json").strip() or "data/commands.json"
        )
        event_file = Path(
            os.getenv("EVENT_FILE", "data/events.json").strip() or "data/events.json"
        )
        api_usage_file = Path(
            os.getenv("API_USAGE_FILE", "data/api_usage.json").strip() or "data/api_usage.json"
        )
        knowledge_gist_id = os.getenv("KNOWLEDGE_GIST_ID", "").strip() or None
        knowledge_github_token = os.getenv("KNOWLEDGE_GITHUB_TOKEN", "").strip() or None

        return cls(
            discord_token=discord_token,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            fallback_model=fallback_model,
            thinking_level=thinking_level,
            system_instruction=system_instruction,
            guild_id=guild_id,
            port=port,
            ai_chat_channel_id=ai_chat_channel_id,
            extra_ai_chat_channel_ids=extra_ai_chat_channel_ids,
            knowledge_channel_id=knowledge_channel_id,
            event_channel_id=event_channel_id,
            event_result_channel_id=event_result_channel_id,
            event_log_channel_id=event_log_channel_id,
            exam_channel_id=exam_channel_id,
            exam_category_id=exam_category_id,
            exam_category_name=exam_category_name,
            ticket_interview_category_id=ticket_interview_category_id,
            ticket_interview_category_name=ticket_interview_category_name,
            ticket_complaint_category_id=ticket_complaint_category_id,
            ticket_complaint_category_name=ticket_complaint_category_name,
            staff_roster_channel_id=staff_roster_channel_id,
            rename_channel_id=rename_channel_id,
            resign_channel_id=resign_channel_id,
            manager_role_name=manager_role_name,
            manager_usernames=manager_usernames,
            trusted_knowledge_bots=trusted_knowledge_bots,
            knowledge_file=knowledge_file,
            skill_file=skill_file,
            command_file=command_file,
            event_file=event_file,
            api_usage_file=api_usage_file,
            knowledge_gist_id=knowledge_gist_id,
            knowledge_github_token=knowledge_github_token,
            gemini_display_model=gemini_display_model,
            gemini_display_fallback_model=gemini_display_fallback_model,
            secondary_fallback_model=secondary_fallback_model,
            primary_timeout=primary_timeout,
            openai_api_key=openai_api_key,
            openai_exam_model=openai_exam_model,
            openai_exam_fallback_model=openai_exam_fallback_model,
            openai_base_url=openai_base_url,
            openai_exam_timeout=openai_exam_timeout,
            api_rpd_limit=api_rpd_limit,
            api_rpm_limit=api_rpm_limit,
            api_tpm_limit=api_tpm_limit,
        )
