"""Event mission system store with local JSON and GitHub Gist cloud backup."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp

from src.mission_generator import DAILY_NHIEMVU_LIMIT, generate_mission_tasks


logger = logging.getLogger(__name__)

VN_TZ = timezone(timedelta(hours=7))
GIST_EVENT_FILENAME = "discord_bot_events.json"
GIST_API_URL = "https://api.github.com/gists/{gist_id}"
CANCEL_COOLDOWN_SECONDS = 5 * 60  # 5 minutes
EVENT_DURATION_DAYS = 3

TIER_INFO: dict[str, dict[str, Any]] = {
    "easy": {
        "label": "NHIỆM VỤ DỄ",
        "short": "Dễ",
        "points": 0.5,
        "task_count": 2,
    },
    "hard": {
        "label": "NHIỆM VỤ KHÓ",
        "short": "Khó",
        "points": 2.0,
        "task_count": 2,
    },
    "super_hard": {
        "label": "NHIỆM VỤ SIÊU KHÓ",
        "short": "Siêu khó",
        "points": 6.0,
        "task_count": 3,
    },
}

REWARD_POOLS: dict[str, list[str]] = {
    "easy": [],
    "hard": [],
    "super_hard": [],
}


def format_points(value: float) -> str:
    """Format points cleanly (e.g. 2.0 -> '2', 0.5 -> '0.5')."""
    return f"{int(value)}" if float(value).is_integer() else f"{value:.1f}"


def normalize_player_key(name: str) -> str:
    """Normalize character name for case-insensitive lookup."""
    return normalize_character_name(name).lower()


def normalize_character_name(raw: str) -> str:
    """Clean markdown/whitespace and normalize spaces to underscores (e.g. 'Vo Quang Tien' -> 'Vo_Quang_Tien')."""
    cleaned = re.sub(r"[*_`~|]+", " ", raw or "").strip()
    cleaned = re.sub(r"^[\-\•\s]+", "", cleaned).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


_ROSTER_LINE_RE = re.compile(
    r"^(?:[\-\•\*\s]*)(?:community\s+advisor|advisors?|senior|support|helper\s+is|helper|ctv)\s+(.+)$",
    re.IGNORECASE,
)
_RENAME_OLD_RE = re.compile(
    r"(?:t[eê]n\s*c[uũ]|ten\s*cu)\s*[:：\-]\s*(.+)",
    re.IGNORECASE,
)
_RENAME_NEW_RE = re.compile(
    r"(?:t[eê]n\s*mu[oố]n\s*[đd][oổ]i|t[eê]n\s*m[oớ]i|ten\s*muon\s*doi|ten\s*moi)\s*[:：\-]\s*(.+)",
    re.IGNORECASE,
)


def parse_staff_roster_names(text: str) -> list[str]:
    """Extract active STAFF character names from a #danh-sach-doi-ngu roster message."""
    names: list[str] = []
    seen: set[str] = set()
    for raw_line in (text or "").splitlines():
        line = re.sub(r"[*_`~]+", "", raw_line).strip()
        if not line:
            continue
        match = _ROSTER_LINE_RE.match(line)
        if not match:
            continue
        candidate = match.group(1).strip()
        if not candidate or candidate.lower() in ("none", "n/a", "-", "trống", "chưa có"):
            continue
        normalized = normalize_character_name(candidate)
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            names.append(normalized)
    return names


def parse_rename_application(text: str) -> tuple[str, str] | None:
    """Parse `(old_name, new_name)` from a #rename application message."""
    old_raw = ""
    new_raw = ""
    for raw_line in (text or "").splitlines():
        line = re.sub(r"[*_`~]+", "", raw_line).strip()
        if not line:
            continue
        if not old_raw:
            m_old = _RENAME_OLD_RE.search(line)
            if m_old:
                old_raw = m_old.group(1).strip()
                continue
        if not new_raw:
            m_new = _RENAME_NEW_RE.search(line)
            if m_new:
                new_raw = m_new.group(1).strip()
                continue
    old_norm = normalize_character_name(old_raw)
    new_norm = normalize_character_name(new_raw)
    if not old_norm or not new_norm:
        return None
    return old_norm, new_norm


def is_rename_approval(text: str) -> bool:
    """Return True if a manager reply in #rename approves the rename request."""
    cleaned = re.sub(r"[#*_`~!?.]+", " ", (text or "")).strip().lower()
    if not cleaned:
        return False
    reject_tokens = ("không duyệt", "khong duyet", "k duyệt", "k duyet", "ko duyệt", "ko duyet", "từ chối", "tu choi", "hủy", "huỷ", "huy")
    if any(tok in cleaned for tok in reject_tokens):
        return False
    return "duyệt" in cleaned or "duyet" in cleaned


_RESIGN_HEADER_RE = re.compile(r"đơn\s*(?:xin\s*)?nghỉ\s*việc|don\s*(?:xin\s*)?nghi\s*viec", re.IGNORECASE)
_RESIGN_NAME_RE = re.compile(r"^\s*[-*•+]?\s*(?:tên|ten|họ\s*tên|ho\s*ten|tên\s*ingame|ten\s*ingame)\s*[:：\-]\s*(.+)$", re.IGNORECASE)


def parse_resign_application(text: str) -> str | None:
    """Parse character name from a #don-nghi-viec resignation form.

    Returns normalized character name (or "" if valid resignation form without name line),
    or None if the message is not a resignation application.
    """
    raw_text = text or ""
    cleaned_all = re.sub(r"[*`~]+", "", raw_text)
    has_header = bool(_RESIGN_HEADER_RE.search(cleaned_all))
    found_name = ""
    has_role_or_reason = False

    for raw_line in cleaned_all.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not found_name:
            m_name = _RESIGN_NAME_RE.match(line)
            if m_name:
                found_name = normalize_character_name(m_name.group(1).strip())
                continue
        low = line.lower()
        if low.startswith(("chức vụ", "chuc vu", "lý do", "lý dó", "ly do")):
            has_role_or_reason = True

    if not has_header and not (found_name and has_role_or_reason):
        return None
    return found_name


def is_resign_approval(text: str) -> bool:
    """Return True if a manager reply in #don-nghi-viec approves the resignation."""
    return is_rename_approval(text)


def is_valid_ingame_name(name: str) -> bool:
    """Return True if ``name`` is a valid SA-MP Ingame name containing `_` (e.g. Tran_Nguyen_Khoi)."""
    cleaned = (name or "").strip()
    if not cleaned or " " in cleaned or "_" not in cleaned:
        return False
    if not (3 <= len(cleaned) <= 40):
        return False
    parts = [p for p in cleaned.split("_") if p]
    if len(parts) < 2:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9_]+", cleaned))


def now_vn() -> datetime:
    """Return current datetime in Vietnam timezone (UTC+7)."""
    return datetime.now(VN_TZ)


@dataclass
class PlayerStats:
    """Persistent stats and current-event rewards for one character name."""

    name: str
    points: float = 0.0
    easy_count: int = 0
    hard_count: int = 0
    super_hard_count: int = 0
    rewards: list[str] = field(default_factory=list)


@dataclass
class ActiveMission:
    """Single active or pending-review mission assigned to a Discord user."""

    mission_id: str
    user_id: int
    discord_name: str
    character_name: str
    tier: str  # easy | hard | super_hard
    tasks: list[str]
    reward: str
    points: float
    status: str  # offered | accepted | pending_review | rejected
    created_at_iso: str
    accepted_at_iso: str | None = None
    log_message_id: int | None = None
    extra_log_message_ids: list[int] = field(default_factory=list)
    proof_urls: list[str] = field(default_factory=list)
    reject_reason: str | None = None
    nhiemvu_quota: int = 0


@dataclass
class MissionHistoryRecord:
    """Same-day finished mission record for /xemnhiemvu (auto-pruned on next day UTC+7)."""

    mission_id: str
    user_id: int
    character_name: str
    tier: str
    tasks: list[str]
    points: float
    status: str  # approved | cancelled | manager_cancelled
    date_vn: str  # YYYY-MM-DD in VN_TZ
    created_at_iso: str
    finished_at_iso: str
    proof_urls: list[str] = field(default_factory=list)
    reason: str | None = None


class EventStore:
    """Manages event lifecycle, active missions, cooldowns, points, and rewards."""

    def __init__(
        self,
        file_path: Path | str = Path("data/events.json"),
        gist_id: str | None = None,
        github_token: str | None = None,
    ) -> None:
        self.file_path = Path(file_path)
        raw_gist = gist_id.strip().rstrip("/") if gist_id else ""
        self.gist_id = raw_gist.split("/")[-1] if raw_gist else None
        self.github_token = github_token.strip() if github_token else None

        self.active: bool = False
        self.started_at_iso: str | None = None
        self.ends_at_iso: str | None = None
        self.players: dict[str, PlayerStats] = {}
        self.active_missions: dict[str, ActiveMission] = {}  # keyed by mission_id
        self.cooldowns: dict[str, float] = {}  # str(user_id) -> unix timestamp
        self.daily_nhiemvu: dict[str, dict[str, Any]] = {}  # str(user_id) -> {"date": YYYY-MM-DD, "used": int}
        self.user_characters: dict[str, str] = {}  # str(user_id) -> canonical Character_Name
        self.staff_roster: list[str] = []  # latest roster names from #danh-sach-doi-ngu
        self.daily_history: list[MissionHistoryRecord] = []  # same-day completed/cancelled missions
        self._save_lock = asyncio.Lock()
        self.load()

    @property
    def cloud_backup_enabled(self) -> bool:
        return bool(self.gist_id and self.github_token)

    def _serialize(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "started_at_iso": self.started_at_iso,
            "ends_at_iso": self.ends_at_iso,
            "players": {k: asdict(v) for k, v in self.players.items()},
            "active_missions": {k: asdict(v) for k, v in self.active_missions.items()},
            "cooldowns": self.cooldowns,
            "daily_nhiemvu": self.daily_nhiemvu,
            "user_characters": self.user_characters,
            "staff_roster": self.staff_roster,
            "daily_history": [asdict(r) for r in self.daily_history],
        }

    def _deserialize(self, raw: dict[str, Any]) -> None:
        self.active = bool(raw.get("active", False))
        self.started_at_iso = raw.get("started_at_iso")
        self.ends_at_iso = raw.get("ends_at_iso")
        self.players = {}
        for k, v in (raw.get("players") or {}).items():
            self.players[k] = PlayerStats(
                name=str(v.get("name", k)),
                points=float(v.get("points", 0.0)),
                easy_count=int(v.get("easy_count", 0)),
                hard_count=int(v.get("hard_count", 0)),
                super_hard_count=int(v.get("super_hard_count", 0)),
                rewards=list(v.get("rewards") or []),
            )
        self.active_missions = {}
        for _k, v in (raw.get("active_missions") or {}).items():
            mid = str(v["mission_id"])
            self.active_missions[mid] = ActiveMission(
                mission_id=mid,
                user_id=int(v["user_id"]),
                discord_name=str(v.get("discord_name", "")),
                character_name=str(v["character_name"]),
                tier=str(v["tier"]),
                tasks=list(v.get("tasks") or []),
                reward=str(v.get("reward", "")),
                points=float(v.get("points", 0.0)),
                status=str(v.get("status", "offered")),
                created_at_iso=str(v.get("created_at_iso", "")),
                accepted_at_iso=v.get("accepted_at_iso"),
                log_message_id=v.get("log_message_id"),
                extra_log_message_ids=[int(x) for x in (v.get("extra_log_message_ids") or [])],
                proof_urls=list(v.get("proof_urls") or []),
                reject_reason=v.get("reject_reason"),
                nhiemvu_quota=int(v.get("nhiemvu_quota", 0)),
            )
        self.cooldowns = {
            str(k): float(v) for k, v in (raw.get("cooldowns") or {}).items()
        }
        self.daily_nhiemvu = {}
        for k, v in (raw.get("daily_nhiemvu") or {}).items():
            if isinstance(v, dict) and v.get("date"):
                self.daily_nhiemvu[str(k)] = {
                    "date": str(v["date"]),
                    "used": max(0, int(v.get("used", 0))),
                }
        self.user_characters = {
            str(k): normalize_character_name(str(v))
            for k, v in (raw.get("user_characters") or {}).items()
            if str(v).strip()
        }
        self.staff_roster = [
            normalize_character_name(str(x))
            for x in (raw.get("staff_roster") or [])
            if str(x).strip()
        ]
        self.daily_history = []
        for item in raw.get("daily_history") or []:
            if not isinstance(item, dict) or not item.get("mission_id"):
                continue
            self.daily_history.append(
                MissionHistoryRecord(
                    mission_id=str(item["mission_id"]),
                    user_id=int(item["user_id"]),
                    character_name=str(item.get("character_name", "")),
                    tier=str(item.get("tier", "easy")),
                    tasks=list(item.get("tasks") or []),
                    points=float(item.get("points", 0.0)),
                    status=str(item.get("status", "approved")),
                    date_vn=str(item.get("date_vn", "")),
                    created_at_iso=str(item.get("created_at_iso", "")),
                    finished_at_iso=str(item.get("finished_at_iso", "")),
                    proof_urls=list(item.get("proof_urls") or []),
                    reason=item.get("reason"),
                )
            )
        self.prune_old_daily_history()

    def load(self) -> None:
        if not self.file_path.exists():
            return
        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
            self._deserialize(raw)
        except Exception:
            logger.exception("Failed to read event store %s; starting fresh", self.file_path)

    def _save_local(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self.file_path.write_text(
            json.dumps(self._serialize(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    async def async_load(self) -> None:
        """Load local state and restore from GitHub Gist if available."""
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
                async with session.get(
                    url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)
                ) as resp:
                    if resp.status != 200:
                        return
                    data = await resp.json()
        except Exception:
            logger.warning("Failed to pull event store from GitHub Gist", exc_info=True)
            return

        file_obj = (data.get("files") or {}).get(GIST_EVENT_FILENAME)
        if not file_obj or not file_obj.get("content"):
            return
        try:
            remote_data = json.loads(file_obj["content"])
            self._deserialize(remote_data)
            self._save_local()
            logger.info("Loaded event store from GitHub Gist (%d players)", len(self.players))
        except Exception:
            logger.warning("Invalid JSON in GitHub Gist event backup", exc_info=True)

    async def save(self) -> None:
        """Persist state locally and asynchronously push backup to GitHub Gist."""
        async with self._save_lock:
            self._save_local()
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
                    GIST_EVENT_FILENAME: {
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
                            logger.warning("GitHub Gist event save returned HTTP %s", resp.status)
            except Exception:
                logger.warning("Failed to save event store to GitHub Gist", exc_info=True)

    def is_event_open(self, now: datetime | None = None) -> bool:
        """Return True if the event is enabled and within its 3-day window."""
        if not self.active or not self.ends_at_iso:
            return False
        current = now or now_vn()
        ends_at = datetime.fromisoformat(self.ends_at_iso)
        return current < ends_at

    async def start_event(self, now: datetime | None = None) -> tuple[datetime, datetime]:
        """Enable the event for 3 days (until 00:00 of day+3 in UTC+7)."""
        current = now or now_vn()
        end_date = (current + timedelta(days=EVENT_DURATION_DAYS)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        self.active = True
        self.started_at_iso = current.isoformat()
        self.ends_at_iso = end_date.isoformat()
        await self.save()
        return current, end_date

    async def close_event(self) -> int:
        """Close the event, clear rewards and active missions, and preserve points."""
        self.active = False
        self.active_missions.clear()
        cleared_rewards = 0
        for player in self.players.values():
            cleared_rewards += len(player.rewards)
            player.rewards.clear()
        await self.save()
        return cleared_rewards

    async def reset_leaderboard(self) -> int:
        """Wipe all leaderboard points, active missions, cooldowns, daily /nhiemvu, and daily history."""
        cleared_players = len(self.players)
        self.players.clear()
        self.active_missions.clear()
        self.cooldowns.clear()
        self.daily_nhiemvu.clear()
        self.daily_history.clear()
        await self.save()
        return cleared_players

    def get_player_points(self, character_name: str) -> float:
        key = normalize_player_key(character_name)
        player = self.players.get(key)
        return player.points if player else 0.0

    def _canonicalize_with_roster(self, name: str) -> str:
        """If name matches an entry in staff_roster case-insensitively, use roster's exact casing."""
        norm = normalize_character_name(name)
        target_key = norm.lower()
        for roster_name in self.staff_roster:
            if roster_name.lower() == target_key:
                return roster_name
        return norm

    def get_user_character_name(self, user_id: int) -> str | None:
        stored = self.user_characters.get(str(user_id))
        if not stored:
            return None
        return self._canonicalize_with_roster(stored)

    async def set_user_character_name(
        self,
        user_id: int,
        character_name: str,
        *,
        save: bool = True,
    ) -> str:
        canonical = self._canonicalize_with_roster(character_name)
        self.user_characters[str(user_id)] = canonical
        if save:
            await self.save()
        return canonical

    async def remove_user_character_name(
        self,
        user_id: int,
        *,
        save: bool = True,
    ) -> str | None:
        """Unbind a Discord user's saved Ingame name (e.g. after approved resignation)."""
        removed = self.user_characters.pop(str(user_id), None)
        if removed is not None and save:
            await self.save()
        return removed

    def is_name_in_roster(self, character_name: str) -> bool:
        """Return True if ``character_name`` matches an active member in #danh-sach-doi-ngu."""
        if not self.staff_roster or not character_name:
            return False
        target = re.sub(r"[^a-z0-9]+", "", character_name.lower())
        if not target:
            return False
        for roster_name in self.staff_roster:
            if re.sub(r"[^a-z0-9]+", "", roster_name.lower()) == target:
                return True
        return False

    async def prune_resigned_user_characters(
        self,
        approved_resignations: dict[int, str],
        *,
        save: bool = True,
    ) -> list[tuple[int, str]]:
        """Remove bound Ingame names for users who have an approved resignation in #don-nghi-viec
        AND are no longer listed in #danh-sach-doi-ngu. Keeps Cloud Gist clean."""
        if not approved_resignations or not self.user_characters:
            return []

        resigned_name_keys = {
            re.sub(r"[^a-z0-9]+", "", name.lower())
            for name in approved_resignations.values()
            if name
        }
        removed: list[tuple[int, str]] = []

        for uid_str, stored_char in list(self.user_characters.items()):
            try:
                uid = int(uid_str)
            except ValueError:
                continue
            stored_key = re.sub(r"[^a-z0-9]+", "", stored_char.lower())
            is_resigned = (uid in approved_resignations) or (
                bool(stored_key) and stored_key in resigned_name_keys
            )
            if not is_resigned:
                continue
            # If the user is currently listed in #danh-sach-doi-ngu, they are active (e.g. rejoined)
            if self.staff_roster and self.is_name_in_roster(stored_char):
                continue
            self.user_characters.pop(uid_str, None)
            removed.append((uid, stored_char))

        if removed and save:
            await self.save()
        return removed

    def match_roster_name(self, display_name: str, username: str = "") -> str | None:
        """Match a Discord member's server nickname or username against staff_roster."""
        if not self.staff_roster:
            return None

        def _simplify(text: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()

        haystacks = [_simplify(display_name), _simplify(username)]
        haystacks_compact = [h.replace(" ", "") for h in haystacks]

        # Sort longest roster names first so specific multi-word names win
        for roster_name in sorted(self.staff_roster, key=len, reverse=True):
            needle = _simplify(roster_name)
            needle_compact = needle.replace(" ", "")
            if len(needle_compact) < 4:
                continue
            for h, hc in zip(haystacks, haystacks_compact):
                if (needle and needle in h) or (needle_compact and needle_compact in hc):
                    return roster_name
        return None

    async def update_staff_roster(
        self, names: list[str], *, save: bool = True
    ) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for n in names:
            norm = normalize_character_name(n)
            if norm and norm.lower() not in seen:
                seen.add(norm.lower())
                cleaned.append(norm)
        if not cleaned:
            return self.staff_roster
        changed = cleaned != self.staff_roster
        self.staff_roster = cleaned
        # Refresh canonical casing for stored user_characters
        for uid, stored in list(self.user_characters.items()):
            updated = self._canonicalize_with_roster(stored)
            if updated != stored:
                self.user_characters[uid] = updated
                changed = True
        if changed and save:
            await self.save()
        return self.staff_roster

    async def apply_character_rename(
        self,
        user_id: int,
        old_name: str,
        new_name: str,
        *,
        save: bool = True,
    ) -> str:
        """Apply an approved rename from #rename: update user binding, active missions, and leaderboard."""
        canonical_new = self._canonicalize_with_roster(new_name)
        old_key = normalize_player_key(old_name)
        new_key = normalize_player_key(canonical_new)

        self.user_characters[str(user_id)] = canonical_new

        # Migrate or merge existing leaderboard stats from old_name -> new_name
        if old_key and old_key != new_key and old_key in self.players:
            old_stats = self.players.pop(old_key)
            if new_key in self.players:
                dest = self.players[new_key]
                dest.name = canonical_new
                dest.points = round(dest.points + old_stats.points, 2)
                dest.easy_count += old_stats.easy_count
                dest.hard_count += old_stats.hard_count
                dest.super_hard_count += old_stats.super_hard_count
                dest.rewards.extend(old_stats.rewards)
            else:
                old_stats.name = canonical_new
                self.players[new_key] = old_stats
        elif new_key in self.players:
            self.players[new_key].name = canonical_new

        # Update character_name on any in-flight missions for this user
        for m in self.active_missions.values():
            if m.user_id == user_id:
                m.character_name = canonical_new

        if save:
            await self.save()
        return canonical_new

    def get_cooldown_remaining(self, user_id: int, now_ts: float | None = None) -> int:
        """Return remaining cooldown seconds for a Discord user (0 if ready)."""
        until = self.cooldowns.get(str(user_id), 0.0)
        current_ts = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
        remaining = int(round(until - current_ts))
        return max(0, remaining)

    def get_user_missions(
        self,
        user_id: int,
        *,
        statuses: tuple[str, ...] | None = None,
    ) -> list[ActiveMission]:
        """Return missions for a user (optionally filtered by status), newest first."""
        matched = [
            m
            for m in self.active_missions.values()
            if m.user_id == user_id and (statuses is None or m.status in statuses)
        ]
        matched.sort(key=lambda m: m.created_at_iso, reverse=True)
        return matched

    def get_working_mission(self, user_id: int) -> ActiveMission | None:
        """Return the user's current un-DONE working mission (offered or accepted)."""
        working = self.get_user_missions(user_id, statuses=("offered", "accepted"))
        return working[0] if working else None

    def get_active_mission(self, user_id: int) -> ActiveMission | None:
        """Return current working mission, or most recent rejected mission if none working."""
        working = self.get_working_mission(user_id)
        if working is not None:
            return working
        rejected = self.get_user_missions(user_id, statuses=("rejected",))
        return rejected[0] if rejected else None

    def get_pending_review_count(self, user_id: int) -> int:
        return len(self.get_user_missions(user_id, statuses=("pending_review",)))

    def find_mission_by_id(self, mission_id: str) -> ActiveMission | None:
        return self.active_missions.get(mission_id)

    @staticmethod
    def _today_vn_str(now: datetime | None = None) -> str:
        return (now or now_vn()).astimezone(VN_TZ).strftime("%Y-%m-%d")

    def _iso_to_vn_date(self, iso_str: str, fallback: str) -> str:
        if not iso_str:
            return fallback
        try:
            return datetime.fromisoformat(iso_str).astimezone(VN_TZ).strftime("%Y-%m-%d")
        except ValueError:
            return fallback

    def prune_old_daily_history(self, now: datetime | None = None) -> int:
        """Remove daily_history entries from previous VN calendar days."""
        today = self._today_vn_str(now)
        before = len(self.daily_history)
        self.daily_history = [r for r in self.daily_history if r.date_vn == today]
        return before - len(self.daily_history)

    def _append_daily_history(
        self,
        mission: ActiveMission,
        final_status: str,
        *,
        now: datetime | None = None,
        reason: str | None = None,
    ) -> None:
        current = now or now_vn()
        today = self._today_vn_str(current)
        self.prune_old_daily_history(now=current)
        m_date = self._iso_to_vn_date(mission.created_at_iso, today)
        if m_date != today:
            return
        self.daily_history = [r for r in self.daily_history if r.mission_id != mission.mission_id]
        self.daily_history.append(
            MissionHistoryRecord(
                mission_id=mission.mission_id,
                user_id=mission.user_id,
                character_name=mission.character_name,
                tier=mission.tier,
                tasks=list(mission.tasks),
                points=mission.points,
                status=final_status,
                date_vn=today,
                created_at_iso=mission.created_at_iso,
                finished_at_iso=current.isoformat(),
                proof_urls=list(mission.proof_urls),
                reason=reason if reason is not None else mission.reject_reason,
            )
        )

    def get_today_user_missions(
        self,
        user_id: int,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return all of a user's missions created today (active + finished), newest first."""
        today = self._today_vn_str(now)
        self.prune_old_daily_history(now=now)
        items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for m in self.active_missions.values():
            if m.user_id != user_id:
                continue
            if self._iso_to_vn_date(m.created_at_iso, today) != today:
                continue
            seen_ids.add(m.mission_id)
            items.append(
                {
                    "mission_id": m.mission_id,
                    "user_id": m.user_id,
                    "character_name": m.character_name,
                    "tier": m.tier,
                    "tasks": list(m.tasks),
                    "points": m.points,
                    "status": m.status,
                    "created_at_iso": m.accepted_at_iso or m.created_at_iso,
                    "proof_urls": list(m.proof_urls),
                    "reason": m.reject_reason,
                }
            )

        for r in self.daily_history:
            if r.user_id != user_id or r.date_vn != today or r.mission_id in seen_ids:
                continue
            seen_ids.add(r.mission_id)
            items.append(
                {
                    "mission_id": r.mission_id,
                    "user_id": r.user_id,
                    "character_name": r.character_name,
                    "tier": r.tier,
                    "tasks": list(r.tasks),
                    "points": r.points,
                    "status": r.status,
                    "created_at_iso": r.created_at_iso,
                    "proof_urls": list(r.proof_urls),
                    "reason": r.reason,
                }
            )

        items.sort(key=lambda x: x["created_at_iso"])
        return items

    def find_today_mission_for_view(
        self,
        user_id: int,
        mission_id: str,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Look up one of today's missions belonging to user_id for /xemnhiemvu detail check."""
        for item in self.get_today_user_missions(user_id, now=now):
            if item["mission_id"] == mission_id:
                return item
        return None

    def get_daily_nhiemvu_used(self, user_id: int, now: datetime | None = None) -> int:
        """Return how many `/nhiemvu` tasks this user has already used today (UTC+7)."""
        rec = self.daily_nhiemvu.get(str(user_id))
        if not rec or rec.get("date") != self._today_vn_str(now):
            return 0
        return max(0, int(rec.get("used", 0)))

    def get_daily_nhiemvu_remaining(self, user_id: int, now: datetime | None = None) -> int:
        """Return remaining `/nhiemvu` daily quota (0..10), reserving in-flight today missions."""
        today = self._today_vn_str(now)
        approved_used = self.get_daily_nhiemvu_used(user_id, now=now)
        inflight_used = 0
        for m in self.active_missions.values():
            if m.user_id != user_id or m.nhiemvu_quota <= 0:
                continue
            try:
                m_date = datetime.fromisoformat(m.created_at_iso).astimezone(VN_TZ).strftime("%Y-%m-%d")
            except ValueError:
                m_date = today
            if m_date == today:
                inflight_used += m.nhiemvu_quota
        return max(0, DAILY_NHIEMVU_LIMIT - (approved_used + inflight_used))

    def _record_daily_nhiemvu(
        self,
        user_id: int,
        count: int,
        now: datetime | None = None,
        *,
        mission_created_at_iso: str | None = None,
    ) -> None:
        if count <= 0:
            return
        ref_dt = now or now_vn()
        if mission_created_at_iso:
            try:
                ref_dt = datetime.fromisoformat(mission_created_at_iso)
            except ValueError:
                pass
        day_str = self._today_vn_str(ref_dt)
        today_str = self._today_vn_str(now)
        # Never charge yesterday's approved mission against today's fresh 10/10 daily quota
        if day_str != today_str:
            return
        prev = self.get_daily_nhiemvu_used(user_id, now=now)
        self.daily_nhiemvu[str(user_id)] = {
            "date": today_str,
            "used": min(DAILY_NHIEMVU_LIMIT, prev + count),
        }

    async def create_mission(
        self,
        *,
        user_id: int,
        discord_name: str,
        character_name: str,
        tier: str,
        now: datetime | None = None,
        now_ts: float | None = None,
    ) -> ActiveMission:
        """Roll time-calibrated random tasks for a tier and attach an offered mission."""
        if self.get_working_mission(user_id) is not None:
            raise ValueError("User already has an active mission")
        if self.get_cooldown_remaining(user_id, now_ts=now_ts) > 0:
            raise ValueError("User is on cancel cooldown")

        info = TIER_INFO[tier]
        current = now or now_vn()
        remaining_nv = self.get_daily_nhiemvu_remaining(user_id, now=current)
        tasks, nhiemvu_quota = generate_mission_tasks(
            tier, remaining_nhiemvu=remaining_nv
        )
        reward_pool = REWARD_POOLS.get(tier) or []
        reward = random.choice(reward_pool) if reward_pool else ""

        mission = ActiveMission(
            mission_id=uuid.uuid4().hex[:10],
            user_id=user_id,
            discord_name=discord_name,
            character_name=character_name.strip(),
            tier=tier,
            tasks=tasks,
            reward=reward,
            points=float(info["points"]),
            status="offered",
            created_at_iso=current.isoformat(),
            nhiemvu_quota=nhiemvu_quota,
        )
        self.active_missions[mission.mission_id] = mission
        await self.save()
        return mission

    async def accept_mission(
        self,
        mission_id: str,
        *,
        log_message_id: int | None = None,
        now: datetime | None = None,
    ) -> ActiveMission | None:
        mission = self.find_mission_by_id(mission_id)
        if mission is None:
            return None
        mission.status = "accepted"
        mission.accepted_at_iso = (now or now_vn()).isoformat()
        if log_message_id is not None:
            mission.log_message_id = log_message_id
        await self.save()
        return mission

    async def submit_proof(
        self,
        user_id: int,
        image_url: str,
        *,
        mission_id: str | None = None,
    ) -> ActiveMission | None:
        return await self.submit_proofs(user_id, [image_url], mission_id=mission_id)

    async def submit_proofs(
        self,
        user_id: int,
        image_urls: list[str],
        *,
        mission_id: str | None = None,
    ) -> ActiveMission | None:
        """Attach proof images to an accepted or rejected mission (waits for DONE click)."""
        cleaned = [u for u in image_urls if u]
        if not cleaned:
            return None

        mission: ActiveMission | None = None
        if mission_id is not None:
            cand = self.find_mission_by_id(mission_id)
            if cand is not None and cand.user_id == user_id and cand.status in ("accepted", "rejected"):
                mission = cand
        else:
            cand = self.get_active_mission(user_id)
            if cand is not None and cand.status in ("accepted", "rejected"):
                mission = cand

        if mission is None:
            return None

        mission.proof_urls.extend(cleaned)
        await self.save()
        return mission

    async def mark_mission_done(
        self,
        mission_id: str,
        user_id: int,
    ) -> ActiveMission | None:
        """Player confirms DONE after submitting proof -> enters pending_review and unlocks new missions."""
        mission = self.find_mission_by_id(mission_id)
        if (
            mission is None
            or mission.user_id != user_id
            or mission.status not in ("accepted", "rejected")
            or not mission.proof_urls
        ):
            return None
        mission.status = "pending_review"
        mission.reject_reason = None
        await self.save()
        return mission

    async def approve_mission(
        self, mission_id: str, *, now: datetime | None = None
    ) -> tuple[ActiveMission, PlayerStats] | None:
        mission = self.find_mission_by_id(mission_id)
        if mission is None or mission.status != "pending_review":
            return None

        key = normalize_player_key(mission.character_name)
        player = self.players.get(key)
        if player is None:
            player = PlayerStats(name=mission.character_name)
            self.players[key] = player
        else:
            player.name = mission.character_name

        player.points = round(player.points + mission.points, 2)
        if mission.tier == "easy":
            player.easy_count += 1
        elif mission.tier == "hard":
            player.hard_count += 1
        else:
            player.super_hard_count += 1
        if mission.reward:
            player.rewards.append(mission.reward)
        if mission.nhiemvu_quota > 0:
            self._record_daily_nhiemvu(
                mission.user_id,
                mission.nhiemvu_quota,
                now=now,
                mission_created_at_iso=mission.created_at_iso,
            )

        self.active_missions.pop(mission.mission_id, None)
        self._append_daily_history(mission, "approved", now=now)
        await self.save()
        return mission, player

    async def reject_mission(self, mission_id: str, reason: str) -> ActiveMission | None:
        mission = self.find_mission_by_id(mission_id)
        if mission is None or mission.status != "pending_review":
            return None
        mission.status = "rejected"
        mission.reject_reason = reason.strip() or "Không đạt yêu cầu"
        await self.save()
        return mission

    async def manager_cancel_mission(
        self,
        mission_id: str,
        reason: str,
        *,
        now: datetime | None = None,
    ) -> ActiveMission | None:
        """Cancel a pending-review mission directly by a manager (no 10-min cooldown)."""
        mission = self.find_mission_by_id(mission_id)
        if mission is None or mission.status != "pending_review":
            return None
        removed = self.active_missions.pop(mission.mission_id, None)
        if removed is None:
            return None
        removed.reject_reason = reason.strip() or "Bị quản lí hủy nhiệm vụ"
        if removed.nhiemvu_quota > 0:
            # Player already submitted proof for this /nhiemvu mission today -> keep quota deducted
            self._record_daily_nhiemvu(
                removed.user_id,
                removed.nhiemvu_quota,
                now=now,
                mission_created_at_iso=removed.created_at_iso,
            )
        self._append_daily_history(
            removed, "manager_cancelled", now=now, reason=removed.reject_reason
        )
        await self.save()
        return removed

    async def adjust_player_points(
        self,
        character_name: str,
        delta: float,
        *,
        create_if_missing: bool = False,
    ) -> tuple[PlayerStats, float, float] | None:
        """Add or subtract event points for a player (clamped at 0.0)."""
        canonical = self._canonicalize_with_roster(character_name)
        if not canonical:
            return None
        key = normalize_player_key(canonical)
        player = self.players.get(key)
        if player is None:
            if not create_if_missing:
                return None
            player = PlayerStats(name=canonical)
            self.players[key] = player
        old_points = player.points
        new_points = max(0.0, round(old_points + delta, 2))
        player.points = new_points
        await self.save()
        return player, old_points, new_points

    async def deduct_player_points(
        self,
        character_name: str,
        amount: float,
    ) -> tuple[PlayerStats, float, float] | None:
        """Deduct event points from an existing player (clamped at 0.0)."""
        if amount <= 0:
            raise ValueError("Deduction amount must be positive")
        return await self.adjust_player_points(
            character_name, -amount, create_if_missing=False
        )

    async def cancel_mission(
        self,
        user_id: int,
        now_ts: float | None = None,
        *,
        mission_id: str | None = None,
        now: datetime | None = None,
    ) -> ActiveMission | None:
        target: ActiveMission | None = None
        if mission_id is not None:
            cand = self.find_mission_by_id(mission_id)
            if cand is not None and cand.user_id == user_id:
                target = cand
        else:
            target = self.get_active_mission(user_id)

        if target is None or target.status == "pending_review":
            return None
        mission = self.active_missions.pop(target.mission_id, None)
        if mission is None:
            return None
        current_ts = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
        self.cooldowns[str(user_id)] = current_ts + CANCEL_COOLDOWN_SECONDS
        self._append_daily_history(mission, "cancelled", now=now)
        await self.save()
        return mission

    def get_leaderboard(self) -> list[PlayerStats]:
        return sorted(
            self.players.values(),
            key=lambda p: (p.points, p.super_hard_count, p.hard_count, p.easy_count),
            reverse=True,
        )

    def get_rewards_summary(self) -> list[PlayerStats]:
        return [p for p in self.get_leaderboard() if p.rewards]


def format_event_announcement(started_at: datetime, ends_at: datetime) -> str:
    """Format the event opening announcement for #nhan-nv-su-kien using Discord Markdown."""
    start_str = started_at.strftime("%d/%m/%Y")
    end_str = ends_at.strftime("00H00 %d/%m/%Y")
    return (
        "# 🏆 SỰ KIỆN CÀY NHIỆM VỤ\n"
        f"> **Thời gian:** `{start_str}` → `{end_str}`\n\n"
        "### 📌 Cấp độ nhiệm vụ & Điểm thi đua\n"
        "1. **Nhiệm vụ Dễ** — Nhẹ, hoàn thành nhanh *(3–5 phút)* · **`+0.5 điểm`**\n"
        "2. **Nhiệm vụ Khó** — Vừa phải *(30–45 phút)* · **`+2 điểm`**\n"
        "3. **Nhiệm vụ Siêu khó** — Độ khó cao *(1–2 tiếng)* · **`+6 điểm`**\n\n"
        "### ⚠️ Lưu ý quan trọng\n"
        "- Chỉ được nhận **1 nhiệm vụ duy nhất** mỗi lần. Nếu tự hủy, cần chờ **5 phút** mới có thể nhận nhiệm vụ mới.\n"
        "- **Hoàn thành là nhận tiếp ngay:** Sau khi hoàn thành nhiệm vụ, nộp đủ ảnh bằng `/nopanh` và bấm **`XÁC NHẬN DONE`**, bạn có thể **nhận ngay nhiệm vụ mới** mà không cần chờ duyệt xong đơn cũ.\n"
        "- Nhập **đúng tên nhân vật** *(có dấu `_`)* khi nhận nhiệm vụ để tránh lỗi hoặc không được cộng điểm.\n"
        "- Xác thực bằng **ảnh chụp màn hình rõ nét**, hiển thị đủ **ngày, giờ, năm** *(không bắt buộc `/time`)*.\n\n"
        "-# Bấm các nút bên dưới để nhận nhiệm vụ · Điểm thi đua dùng để xét bảng xếp hạng `/xemtop`."
    )


def format_mission_card(
    mission: ActiveMission,
    current_points: float,
    *,
    confirmed: bool = False,
) -> str:
    """Format the ephemeral mission card shown to the member."""
    tier_label = TIER_INFO[mission.tier]["label"]
    pts_str = format_points(mission.points)
    cur_str = format_points(current_points)
    task_lines = "\n".join(f"- {t}" for t in mission.tasks)

    reward_line = f"- {mission.reward}\n" if mission.reward else ""
    text = (
        f"## 🎯 {tier_label}\n"
        f"> **Thành viên:** `{mission.character_name}`\n"
        f"> **Điểm thi đua hiện có:** **{cur_str}** điểm\n\n"
        "### 📋 Nhiệm vụ cần hoàn thành\n"
        f"{task_lines}\n\n"
        "### 🎁 Phần thưởng\n"
        f"{reward_line}"
        f"- Cộng **`+{pts_str} điểm`** thi đua"
    )
    if confirmed:
        text += (
            "\n\n> 📸 **Nộp bằng chứng:** Dùng lệnh `/nopanh` để nộp ảnh *(tối đa 10 ảnh/lần, dùng nhiều lần để cộng dồn)*.\n"
            "> ✅ **Gửi duyệt & mở khóa:** Sau khi nộp đủ ảnh, bấm nút **`XÁC NHẬN DONE`** bên dưới để chuyển đơn sang **Đang chờ duyệt** và nhận ngay nhiệm vụ mới!\n"
            "-# Bạn có thể nhận nhiệm vụ mới không giới hạn ngay sau khi bấm DONE đơn cũ."
        )
    else:
        text += "\n\n-# Bấm **XÁC NHẬN** để nhận làm nhiệm vụ, hoặc **HỦY BỎ** (chờ 5 phút trước khi nhận lại)."
    return text


def format_log_card(
    mission: ActiveMission,
    current_points: float,
    status_label: str,
) -> str:
    """Format the mission data log card posted into #log-ai."""
    tier_label = TIER_INFO[mission.tier]["label"]
    pts_str = format_points(mission.points)
    cur_str = format_points(current_points)
    dt = datetime.fromisoformat(mission.accepted_at_iso or mission.created_at_iso).astimezone(VN_TZ)
    time_str = dt.strftime("%d/%m/%Y lúc %H:%M")
    task_lines = "\n".join(f"- {t}" for t in mission.tasks)

    meta_lines = [
        f"## 📋 {tier_label}",
        f"> **Thành viên:** `{mission.character_name}` (<@{mission.user_id}>)",
        f"> **Thời gian nhận:** `{time_str}`",
        f"> **Trạng thái:** **{status_label}**",
    ]
    if mission.proof_urls:
        meta_lines.append(
            f"> **Điểm hiện có:** **{cur_str}** điểm · **Bằng chứng:** **{len(mission.proof_urls)} ảnh**"
        )
    else:
        meta_lines.append(f"> **Điểm hiện có:** **{cur_str}** điểm")

    if mission.reject_reason:
        reason_label = "Lý do hủy" if "hủy" in status_label.lower() else "Lý do không duyệt / bổ sung"
        meta_lines.append(f"> **{reason_label}:** {mission.reject_reason}")

    reward_line = f"- {mission.reward}\n" if mission.reward else ""
    return (
        "\n".join(meta_lines)
        + "\n\n### 📌 Danh sách nhiệm vụ\n"
        + f"{task_lines}\n\n"
        + "### 🎁 Phần thưởng\n"
        + reward_line
        + f"- Cộng **`+{pts_str} điểm`** thi đua"
    )


def format_public_result(
    mission: ActiveMission,
    *,
    status_label: str,
    actor_name: str,
    reason: str | None = None,
) -> str:
    """Format the public status announcement posted into #nhan-nv-su-kien."""
    tier_label = TIER_INFO[mission.tier]["label"]
    dt = datetime.fromisoformat(mission.accepted_at_iso or mission.created_at_iso).astimezone(VN_TZ)
    hour_str = dt.strftime("%H:%M")
    date_str = dt.strftime("%d/%m/%Y")

    lowered = status_label.lower()
    if "hủy" in lowered:
        icon = "❌"
    elif "không duyệt" in lowered or "bổ sung" in lowered:
        icon = "📝"
    elif "duyệt" in lowered:
        icon = "✅"
    else:
        icon = "📌"

    lines = [
        f"### {icon} KẾT QUẢ {tier_label}",
        f"> **Thành viên:** <@{mission.user_id}> (`{mission.character_name}`)",
        f"> **Trạng thái:** **{status_label}**",
        f"> **Người xử lý:** `{actor_name}`",
        f"> **Thời gian nhận:** `{hour_str}` · `{date_str}`",
    ]
    if reason:
        lines.append(f"> **Lý do:** {reason}")
    return "\n".join(lines)
