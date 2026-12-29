"""Persistent knowledge store with optional GitHub Gist cloud backup."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp

from src.samp_rules import GtaAeCommand


logger = logging.getLogger(__name__)

GIST_FILENAME = "discord_bot_knowledge.json"
SKILL_GIST_FILENAME = "discord_bot_skills.json"
COMMAND_GIST_FILENAME = "discord_bot_commands.json"
GIST_API_URL = "https://api.github.com/gists/{gist_id}"

MAX_SKILLS = 20
MAX_SKILL_CHARS = 500
MAX_CUSTOM_COMMANDS = 300
MAX_COMMAND_MEANING_CHARS = 300
DEFAULT_EXAM_KNOWLEDGE_MAX_CHARS = 4500
DEFAULT_EXAM_ENTRY_MAX_CHARS = 1200

VALID_KNOWLEDGE_SCOPES = ("all", "chat")

_EXAM_EXCLUDED_KEY_PREFIXES = (
    "staff_help_report",
    "help_report",
    "nightly_report",
)

# Block internal STAFF disciplinary codes (S01..S39, điểm CP/BKD) & nightly help tables from leaking into /thithu
_EXAM_BLOCKED_CONTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bs0?[1-9]\b|\bs[1-3][0-9]\b", re.IGNORECASE),
    re.compile(r"nội\s+quy\s+staff|noi\s+quy\s+staff", re.IGNORECASE),
    re.compile(r"(?:điểm|diem|trừ|tru|cộng|cong|phạt|phat|mức|muc)\s+cp\b|\bcheckpoint\b|\bbkd\b", re.IGNORECASE),
    re.compile(r"bảng\s+(?:tổng\s+hợp|báo\s+cáo|số\s+help)|số\s+help\s+(?:tích\s+lũy|trong\s+tháng)", re.IGNORECASE),
)

_COMMAND_LINE_RE = re.compile(
    r"^\s*(?:[-*•–—]|\d+[.)])?\s*`?(/[a-zA-Z0-9_]+(?:\s+(?:[a-zA-Z0-9_]+|\[[^\]]+\]|<[^>]+>)){0,3})`?\s*(?::|—|–|-|\|)\s*(.+?)\s*$"
)
_BRACKET_ARG_RE = re.compile(r"\s*(?:\[[^\]]+\]|<[^>]+>)")


def normalize_knowledge_scope(scope: str | None) -> str:
    """Normalize knowledge scope into ``'all'`` (chat + exam) or ``'chat'`` (chat only)."""
    cleaned = (scope or "all").strip().lower()
    if cleaned in ("chat", "chat_only", "ai_only", "only_chat"):
        return "chat"
    return "all"


def normalize_command_key(command: str) -> str:
    """Normalize an in-game slash command into a stable lowercase lookup key.

    Strips placeholder arguments like ``[id]`` or ``<slot>`` while preserving real
    subcommands like ``/closet add`` or ``/nangcap armor``.
    """
    cleaned = (command or "").strip().strip("`").strip()
    if not cleaned:
        return ""
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"
    cleaned = _BRACKET_ARG_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def clean_command_display(command: str) -> str:
    """Clean display formatting of an in-game slash command (preserves `[arg]` hints)."""
    cleaned = (command or "").strip().strip("`").strip()
    if not cleaned:
        return ""
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_command_lines(raw_text: str) -> list[tuple[str, str]]:
    """Parse one or more ``/command : meaning`` entries from multiline or semicolon-separated text."""
    if not raw_text or not raw_text.strip():
        return []

    # Support either newline-separated or semicolon-separated commands (e.g. "/a : x; /b : y")
    raw_lines: list[str] = []
    for line in raw_text.replace("\r\n", "\n").splitlines():
        if ";" in line and line.count("/") >= 2:
            raw_lines.extend(part for part in line.split(";") if part.strip())
        else:
            raw_lines.append(line)

    parsed: list[tuple[str, str]] = []
    seen_keys: dict[str, int] = {}
    for line in raw_lines:
        match = _COMMAND_LINE_RE.match(line.strip())
        if not match:
            continue
        cmd_display = clean_command_display(match.group(1))
        meaning = re.sub(r"\s+", " ", match.group(2)).strip()
        if not cmd_display or not meaning:
            continue
        if len(meaning) > MAX_COMMAND_MEANING_CHARS:
            meaning = meaning[: MAX_COMMAND_MEANING_CHARS - 1].rstrip() + "…"
        key = normalize_command_key(cmd_display)
        if not key or key == "/":
            continue
        if key in seen_keys:
            parsed[seen_keys[key]] = (cmd_display, meaning)
        else:
            seen_keys[key] = len(parsed)
            parsed.append((cmd_display, meaning))
    return parsed


def is_exam_safe_knowledge(entry: "KnowledgeEntry") -> bool:
    """Return True if a /teach entry is safe and appropriate to expose to /thithu."""
    if normalize_knowledge_scope(entry.scope) == "chat":
        return False
    if entry.key:
        key_low = entry.key.strip().lower()
        if any(key_low.startswith(prefix) for prefix in _EXAM_EXCLUDED_KEY_PREFIXES):
            return False
    text = entry.content or ""
    if any(pattern.search(text) for pattern in _EXAM_BLOCKED_CONTENT_PATTERNS):
        return False
    return True


@dataclass(frozen=True)
class KnowledgeEntry:
    """Single piece of knowledge taught to the bot by a manager."""

    id: int
    content: str
    author: str
    created_at: str
    key: str | None = None
    scope: str = "all"


@dataclass(frozen=True)
class CustomGameCommand:
    """Custom or overridden GTA-AE in-game command managed via Discord."""

    command: str
    meaning: str
    category: str = "custom"
    author: str = "unknown"
    updated_at: str = ""


class KnowledgeStore:
    """Manages bot knowledge persisted to JSON and optionally backed up to a GitHub Gist."""

    def __init__(
        self,
        file_path: Path | str = Path("data/knowledge.json"),
        gist_id: str | None = None,
        github_token: str | None = None,
        gist_filename: str = GIST_FILENAME,
    ) -> None:
        self.file_path = Path(file_path)
        raw_gist = gist_id.strip().rstrip("/") if gist_id else ""
        self.gist_id = raw_gist.split("/")[-1] if raw_gist else None
        self.github_token = github_token.strip() if github_token else None
        self.gist_filename = gist_filename
        self._entries: list[KnowledgeEntry] = []
        self._next_id = 1
        self.last_cloud_error: str | None = None
        self.load()

    @property
    def cloud_backup_enabled(self) -> bool:
        """Return True when both GitHub Gist ID and token are configured."""
        return bool(self.gist_id and self.github_token)

    def _deserialize(self, raw_data: dict[str, Any]) -> None:
        entries: list[KnowledgeEntry] = []
        max_id = 0
        for item in raw_data.get("entries", []):
            entry_id = int(item["id"])
            content = str(item["content"]).strip()
            if not content:
                continue
            entries.append(
                KnowledgeEntry(
                    id=entry_id,
                    content=content,
                    author=str(item.get("author", "unknown")),
                    created_at=str(item.get("created_at", "")),
                    key=str(item["key"]).strip() if item.get("key") else None,
                    scope=normalize_knowledge_scope(item.get("scope")),
                )
            )
            if entry_id > max_id:
                max_id = entry_id

        self._entries = entries
        self._next_id = max(int(raw_data.get("next_id", max_id + 1)), max_id + 1)

    def _serialize(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "entries": [asdict(entry) for entry in self._entries],
        }

    def load(self) -> None:
        """Load knowledge entries from the local JSON file if it exists."""
        if not self.file_path.exists():
            self._entries = []
            self._next_id = 1
            return

        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
            self._deserialize(raw)
        except Exception:
            logger.exception("Failed to read knowledge file %s; starting empty", self.file_path)
            self._entries = []
            self._next_id = 1

    def _save_local(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._serialize(), ensure_ascii=False, indent=2)
        self.file_path.write_text(payload, encoding="utf-8")

    async def async_load(self) -> None:
        """Load local entries and pull newer backup from GitHub Gist if configured."""
        self.load()
        if not self.cloud_backup_enabled:
            return

        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "discord-gemini-bot",
        }
        url = GIST_API_URL.format(gist_id=self.gist_id)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status != 200:
                        self.last_cloud_error = f"HTTP {resp.status}"
                        logger.warning("GitHub Gist load returned HTTP %s", resp.status)
                        return
                    data = await resp.json()
                    self.last_cloud_error = None
        except Exception as exc:
            self.last_cloud_error = type(exc).__name__
            logger.warning("Failed to pull knowledge backup from GitHub Gist", exc_info=True)
            return

        files = data.get("files") or {}
        file_obj = files.get(self.gist_filename)
        if not file_obj or not file_obj.get("content"):
            return

        try:
            remote_data = json.loads(file_obj["content"])
            self._deserialize(remote_data)
            self._save_local()
            logger.info(
                "Loaded %d entries from GitHub Gist (%s)",
                len(self._entries),
                self.gist_filename,
            )
        except Exception:
            logger.warning(
                "Invalid JSON in GitHub Gist backup (%s)",
                self.gist_filename,
                exc_info=True,
            )

    async def _save_cloud(self) -> None:
        if not self.cloud_backup_enabled:
            return

        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "discord-gemini-bot",
        }
        url = GIST_API_URL.format(gist_id=self.gist_id)
        payload = {
            "files": {
                self.gist_filename: {
                    "content": json.dumps(self._serialize(), ensure_ascii=False, indent=2)
                }
            }
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.patch(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status >= 400:
                        self.last_cloud_error = f"HTTP {resp.status}"
                        logger.warning("GitHub Gist save returned HTTP %s", resp.status)
                    else:
                        self.last_cloud_error = None
        except Exception as exc:
            self.last_cloud_error = type(exc).__name__
            logger.warning("Failed to push knowledge backup to GitHub Gist", exc_info=True)

    async def add(
        self,
        content: str,
        author: str,
        *,
        key: str | None = None,
        scope: str = "all",
    ) -> KnowledgeEntry:
        """Add a new knowledge entry and persist it."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Nội dung kiến thức không được để trống.")

        entry = KnowledgeEntry(
            id=self._next_id,
            content=cleaned,
            author=author,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            key=key.strip() if key else None,
            scope=normalize_knowledge_scope(scope),
        )
        self._next_id += 1
        self._entries.append(entry)
        self._save_local()
        await self._save_cloud()
        return entry

    async def upsert(
        self,
        key: str,
        content: str,
        author: str,
        *,
        scope: str | None = None,
    ) -> tuple[KnowledgeEntry, bool]:
        """Update an existing entry with ``key`` in place, or insert a new one."""
        cleaned_key = key.strip()
        cleaned_content = content.strip()
        if not cleaned_key or not cleaned_content:
            raise ValueError("Key và nội dung kiến thức không được để trống.")

        resolved_scope = (
            normalize_knowledge_scope(scope)
            if scope is not None
            else (
                "chat"
                if any(cleaned_key.lower().startswith(p) for p in _EXAM_EXCLUDED_KEY_PREFIXES)
                else "all"
            )
        )
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        for index, existing in enumerate(self._entries):
            if existing.key == cleaned_key:
                updated_entry = KnowledgeEntry(
                    id=existing.id,
                    content=cleaned_content,
                    author=author,
                    created_at=now_str,
                    key=cleaned_key,
                    scope=resolved_scope,
                )
                self._entries[index] = updated_entry
                self._save_local()
                await self._save_cloud()
                return updated_entry, True

        created_entry = await self.add(
            cleaned_content,
            author=author,
            key=cleaned_key,
            scope=resolved_scope,
        )
        return created_entry, False

    async def remove(self, entry_id: int) -> KnowledgeEntry | None:
        """Remove a knowledge entry by ID and persist the change."""
        for index, entry in enumerate(self._entries):
            if entry.id == entry_id:
                removed = self._entries.pop(index)
                self._save_local()
                await self._save_cloud()
                return removed
        return None

    async def clear(self) -> int:
        """Remove all stored knowledge entries and return how many were cleared."""
        count = len(self._entries)
        if count == 0:
            return 0
        self._entries.clear()
        self._save_local()
        await self._save_cloud()
        return count

    def list_entries(self) -> list[KnowledgeEntry]:
        """Return a shallow copy of all stored knowledge entries."""
        return list(self._entries)

    def build_prompt_section(self) -> str:
        """Format stored knowledge for injection into Gemini system_instruction."""
        if not self._entries:
            return ""

        lines = [
            "[KIẾN THỨC & TÀI LIỆU THAM KHẢO TỪ NGƯỜI QUẢN LÝ]",
            "Đây là kho dữ liệu tham khảo của server. Chỉ sử dụng các phần phù hợp và KHÔNG bị cấm bởi mục [KỸ NĂNG & QUY TẮC BẮT BUỘC] ở cuối hướng dẫn.",
            "Nếu thành viên STAFF hỏi về số help trong tháng hoặc số help tích lũy (tổng số help từ khi tham gia đến hiện tại), hãy tra cứu đúng tên trong bảng số liệu mới nhất bên dưới và trả lời rõ ràng, chính xác:",
        ]
        for entry in self._entries:
            lines.append(f"- (#{entry.id}) {entry.content}")
        return "\n".join(lines)

    def build_exam_prompt_section(
        self,
        *,
        max_chars: int = DEFAULT_EXAM_KNOWLEDGE_MAX_CHARS,
        per_entry_max_chars: int = DEFAULT_EXAM_ENTRY_MAX_CHARS,
        keywords: Sequence[str] | None = None,
    ) -> str:
        """Build a compact, auto-filtered /teach reference block safe for /thithu.

        Automatically excludes ``scope='chat'`` entries, nightly help reports, and
        internal Staff disciplinary codes (S01..S39, CP/BKD) and stays strictly
        under ``max_chars`` to protect TPM limits and generation speed.
        """
        safe_entries = [entry for entry in self._entries if is_exam_safe_knowledge(entry)]
        if not safe_entries or max_chars <= 0:
            return ""

        norm_keywords = [
            kw.strip().lower()
            for kw in (keywords or ())
            if kw and len(kw.strip()) >= 2
        ]

        def _rank_key(entry: KnowledgeEntry) -> tuple[int, int]:
            low = entry.content.lower()
            hits = sum(1 for kw in norm_keywords if kw in low)
            # Prefer keyword relevance first, then newest entries (higher ID)
            return (hits, entry.id)

        ranked = sorted(safe_entries, key=_rank_key, reverse=True)
        header = (
            "[KIẾN THỨC SERVER BỔ SUNG TỪ /TEACH — ĐÃ LỌC AN TOÀN CHO THI THỬ]\n"
            "Chỉ tham khảo thông tin game/job/lệnh/nghiệp vụ hợp lệ dưới đây nếu liên quan trực tiếp đến đề bài; "
            "TUYỆT ĐỐI không dùng nội quy nội bộ hay bịa thêm thông tin ngoài thực tế:"
        )
        selected_lines: list[str] = []
        used_chars = len(header) + 1

        for entry in ranked:
            snippet = entry.content.strip()
            if len(snippet) > per_entry_max_chars:
                snippet = snippet[: per_entry_max_chars - 1].rstrip() + "…"
            line = f"- (#{entry.id}) {snippet}"
            if used_chars + len(line) + 1 > max_chars:
                remaining = max_chars - used_chars - 12
                if remaining >= 120 and not selected_lines:
                    truncated = snippet[: remaining - 1].rstrip() + "…"
                    selected_lines.append(f"- (#{entry.id}) {truncated}")
                break
            selected_lines.append(line)
            used_chars += len(line) + 1

        if not selected_lines:
            return ""
        return header + "\n" + "\n".join(selected_lines)


class GameCommandStore:
    """Manages custom/overridden GTA-AE in-game commands in `discord_bot_commands.json`."""

    def __init__(
        self,
        file_path: Path | str = Path("data/commands.json"),
        gist_id: str | None = None,
        github_token: str | None = None,
        gist_filename: str = COMMAND_GIST_FILENAME,
        *,
        max_commands: int = MAX_CUSTOM_COMMANDS,
    ) -> None:
        self.file_path = Path(file_path)
        raw_gist = gist_id.strip().rstrip("/") if gist_id else ""
        self.gist_id = raw_gist.split("/")[-1] if raw_gist else None
        self.github_token = github_token.strip() if github_token else None
        self.gist_filename = gist_filename
        self.max_commands = max_commands
        self._commands: dict[str, CustomGameCommand] = {}
        self._disabled_keys: set[str] = set()
        self.last_cloud_error: str | None = None
        self.load()

    @property
    def cloud_backup_enabled(self) -> bool:
        return bool(self.gist_id and self.github_token)

    def _deserialize(self, raw_data: dict[str, Any]) -> None:
        cmds: dict[str, CustomGameCommand] = {}
        for item in raw_data.get("commands", []):
            if not isinstance(item, dict):
                continue
            cmd_display = clean_command_display(str(item.get("command", "")))
            meaning = str(item.get("meaning", "")).strip()
            key = normalize_command_key(cmd_display)
            if not key or not meaning:
                continue
            cmds[key] = CustomGameCommand(
                command=cmd_display,
                meaning=meaning,
                category=str(item.get("category", "custom") or "custom").strip(),
                author=str(item.get("author", "unknown")),
                updated_at=str(item.get("updated_at", "")),
            )
        disabled = {
            normalize_command_key(str(k))
            for k in raw_data.get("disabled", [])
            if normalize_command_key(str(k))
        }
        self._commands = cmds
        self._disabled_keys = disabled - set(cmds.keys())

    def _serialize(self) -> dict[str, Any]:
        return {
            "commands": [asdict(cmd) for cmd in self._commands.values()],
            "disabled": sorted(self._disabled_keys),
        }

    def load(self) -> None:
        if not self.file_path.exists():
            self._commands = {}
            self._disabled_keys = set()
            return
        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
            self._deserialize(raw)
        except Exception:
            logger.exception("Failed to read game commands file %s; starting empty", self.file_path)
            self._commands = {}
            self._disabled_keys = set()

    def _save_local(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._serialize(), ensure_ascii=False, indent=2)
        self.file_path.write_text(payload, encoding="utf-8")

    async def async_load(self) -> None:
        self.load()
        if not self.cloud_backup_enabled:
            return

        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "discord-gemini-bot",
        }
        url = GIST_API_URL.format(gist_id=self.gist_id)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status != 200:
                        self.last_cloud_error = f"HTTP {resp.status}"
                        logger.warning("GitHub Gist command load returned HTTP %s", resp.status)
                        return
                    data = await resp.json()
                    self.last_cloud_error = None
        except Exception as exc:
            self.last_cloud_error = type(exc).__name__
            logger.warning("Failed to pull game commands from GitHub Gist", exc_info=True)
            return

        files = data.get("files") or {}
        file_obj = files.get(self.gist_filename)
        if not file_obj or not file_obj.get("content"):
            return
        try:
            remote_data = json.loads(file_obj["content"])
            self._deserialize(remote_data)
            self._save_local()
            logger.info(
                "Loaded %d custom command(s) from GitHub Gist (%s)",
                len(self._commands),
                self.gist_filename,
            )
        except Exception:
            logger.warning("Invalid JSON in GitHub Gist commands (%s)", self.gist_filename, exc_info=True)

    async def _save_cloud(self) -> None:
        if not self.cloud_backup_enabled:
            return
        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "discord-gemini-bot",
        }
        url = GIST_API_URL.format(gist_id=self.gist_id)
        payload = {
            "files": {
                self.gist_filename: {
                    "content": json.dumps(self._serialize(), ensure_ascii=False, indent=2)
                }
            }
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.patch(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status >= 400:
                        self.last_cloud_error = f"HTTP {resp.status}"
                        logger.warning("GitHub Gist command save returned HTTP %s", resp.status)
                    else:
                        self.last_cloud_error = None
        except Exception as exc:
            self.last_cloud_error = type(exc).__name__
            logger.warning("Failed to push game commands to GitHub Gist", exc_info=True)

    def list_custom_commands(self) -> list[CustomGameCommand]:
        return list(self._commands.values())

    def list_disabled_keys(self) -> list[str]:
        return sorted(self._disabled_keys)

    async def upsert_many(
        self,
        items: Sequence[tuple[str, str]],
        *,
        author: str,
        category: str = "custom",
        base_commands: Sequence[GtaAeCommand] = (),
    ) -> tuple[list[CustomGameCommand], list[CustomGameCommand]]:
        """Add or update multiple commands atomically (returns ``(added, updated)``)."""
        if not items:
            raise ValueError("Không tìm thấy lệnh hợp lệ nào theo định dạng `/tenlenh : công dụng`.")

        base_keys = {normalize_command_key(c.command) for c in base_commands}
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        added: list[CustomGameCommand] = []
        updated: list[CustomGameCommand] = []

        # Count genuinely new keys to enforce max_commands budget
        new_keys = {
            normalize_command_key(cmd)
            for cmd, _ in items
            if normalize_command_key(cmd) and normalize_command_key(cmd) not in self._commands
        }
        if len(self._commands) + len(new_keys) > self.max_commands:
            raise ValueError(
                f"Vượt quá giới hạn tối đa **{self.max_commands} lệnh tùy chỉnh** "
                f"(hiện có {len(self._commands)} lệnh). Hãy xóa bớt lệnh cũ bằng `/xoalenh`."
            )

        for raw_cmd, raw_meaning in items:
            cmd_display = clean_command_display(raw_cmd)
            meaning = re.sub(r"\s+", " ", raw_meaning).strip()
            key = normalize_command_key(cmd_display)
            if not key or key == "/" or not meaning:
                continue
            if len(meaning) > MAX_COMMAND_MEANING_CHARS:
                meaning = meaning[: MAX_COMMAND_MEANING_CHARS - 1].rstrip() + "…"
            existed = key in self._commands or (key in base_keys and key not in self._disabled_keys)
            entry = CustomGameCommand(
                command=cmd_display,
                meaning=meaning,
                category=category or "custom",
                author=author,
                updated_at=now_str,
            )
            self._commands[key] = entry
            self._disabled_keys.discard(key)
            if existed:
                updated.append(entry)
            else:
                added.append(entry)

        if not added and not updated:
            raise ValueError("Không tìm thấy lệnh hợp lệ nào để lưu.")

        self._save_local()
        await self._save_cloud()
        return added, updated

    async def remove_command(
        self,
        raw_command: str,
        *,
        base_commands: Sequence[GtaAeCommand] = (),
    ) -> tuple[str, str]:
        """Remove a custom command or disable a built-in command.

        Returns ``(status, display_command)`` where ``status`` is one of:
        ``'deleted_custom'``, ``'reverted_builtin'``, ``'disabled_builtin'``, ``'not_found'``.
        """
        key = normalize_command_key(raw_command)
        if not key or key == "/":
            return ("not_found", raw_command.strip())

        base_map = {normalize_command_key(c.command): c for c in base_commands}

        if key in self._commands:
            removed = self._commands.pop(key)
            self._save_local()
            await self._save_cloud()
            if key in base_map:
                return ("reverted_builtin", removed.command)
            return ("deleted_custom", removed.command)

        if key in base_map and key not in self._disabled_keys:
            self._disabled_keys.add(key)
            self._save_local()
            await self._save_cloud()
            return ("disabled_builtin", base_map[key].command)

        return ("not_found", clean_command_display(raw_command))

    def merged_commands(self, base_commands: Sequence[GtaAeCommand]) -> list[GtaAeCommand]:
        """Merge built-in commands with custom overrides/additions, excluding disabled keys."""
        merged: list[GtaAeCommand] = []
        seen_keys: set[str] = set()

        for base in base_commands:
            key = normalize_command_key(base.command)
            if key in self._disabled_keys:
                continue
            seen_keys.add(key)
            if key in self._commands:
                custom = self._commands[key]
                merged.append(
                    GtaAeCommand(
                        command=custom.command,
                        meaning=custom.meaning,
                        category=custom.category if custom.category != "custom" else base.category,
                    )
                )
            else:
                merged.append(base)

        for key, custom in self._commands.items():
            if key in seen_keys:
                continue
            merged.append(
                GtaAeCommand(
                    command=custom.command,
                    meaning=custom.meaning,
                    category=custom.category or "custom",
                )
            )
        return merged

    def build_prompt_section(self, base_commands: Sequence[GtaAeCommand]) -> str:
        """Format all active GTA-AE commands (built-in + custom overrides) for AI chat."""
        active = self.merged_commands(base_commands)
        if not active:
            return ""
        lines = [
            "[DANH SÁCH LỆNH GAME GTA-AE CHÍNH THỨC — ƯU TIÊN BẢN MỚI NHẤT]",
            "Khi người chơi hoặc STAFF hỏi về lệnh trong game GTA-AE, ưu tiên tra cứu và trả lời chính xác theo danh sách này (nếu khác với ghi chú cũ trong /teach thì ưu tiên danh sách này):",
        ]
        for cmd in active:
            lines.append(f"- {cmd.command}: {cmd.meaning}")
        return "\n".join(lines)


class SkillStore(KnowledgeStore):
    """Stores compact behavioral skills/rules in a separate Gist file (`discord_bot_skills.json`)."""

    def __init__(
        self,
        file_path: Path | str = Path("data/skills.json"),
        gist_id: str | None = None,
        github_token: str | None = None,
        *,
        max_skills: int = MAX_SKILLS,
        max_chars: int = MAX_SKILL_CHARS,
    ) -> None:
        self.max_skills = max_skills
        self.max_chars = max_chars
        super().__init__(
            file_path=file_path,
            gist_id=gist_id,
            github_token=github_token,
            gist_filename=SKILL_GIST_FILENAME,
        )

    async def add(self, content: str, author: str, *, key: str | None = None) -> KnowledgeEntry:
        """Add a behavioral skill enforcing max count and compact character budget."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Nội dung kỹ năng không được để trống.")
        if len(self._entries) >= self.max_skills:
            raise ValueError(
                f"Đã đạt giới hạn tối đa **{self.max_skills} kỹ năng** để tránh tốn token và xung đột hành vi. "
                "Hãy dùng `/skills` để xem và `/forgetskill <id>` để xóa kỹ năng cũ trước khi thêm mới."
            )
        if len(cleaned) > self.max_chars:
            cleaned = cleaned[: self.max_chars - 1].rstrip() + "…"
        return await super().add(cleaned, author=author, key=key)

    def build_prompt_section(self) -> str:
        """Format stored skills as behavioral rules injected before knowledge facts."""
        if not self._entries:
            return ""

        lines = [
            "[KỸ NĂNG & QUY TẮC BẮT BUỘC — ƯU TIÊN CAO NHẤT]",
            "BẮT BUỘC kiểm tra và tuân thủ NGHIÊM NGẶT mọi kỹ năng và ĐIỀU CẤM bên dưới trước khi trả lời (áp dụng cho cả lúc tạo câu hỏi/tình huống lẫn lúc đưa đáp án/giải thích).",
            "Nếu bất kỳ kỹ năng nào CẤM dùng một nhóm luật, mã quy định, mức phạt hoặc tài liệu trong kho kiến thức phía trên (ví dụ cấm Luật S / S01, S02... hoặc CP/checkpoint/BKD), TUYỆT ĐỐI KHÔNG nhắc tên, KHÔNG trích dẫn, KHÔNG đặt câu hỏi và KHÔNG đưa vào đáp án.",
            "Nguyên tắc lõi: KHÔNG bịa đặt số liệu, giữ an toàn thông tin; nếu 2 kỹ năng trùng chủ đề thì ưu tiên kỹ năng có số ID lớn hơn (mới hơn):",
        ]
        for entry in self._entries:
            lines.append(f"- (Skill #{entry.id}) {entry.content}")
        return "\n".join(lines)
