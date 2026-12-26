"""Event mission system store with local JSON and GitHub Gist cloud backup."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp


logger = logging.getLogger(__name__)

VN_TZ = timezone(timedelta(hours=7))
GIST_EVENT_FILENAME = "discord_bot_events.json"
GIST_API_URL = "https://api.github.com/gists/{gist_id}"
CANCEL_COOLDOWN_SECONDS = 10 * 60  # 10 minutes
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

# Placeholder mission & reward pools (easy to replace when user provides final list)
MISSION_POOLS: dict[str, list[str]] = {
    "easy": [
        "[Mẫu Dễ 1] Chụp ảnh check-in tại khu vực trung tâm thành phố.",
        "[Mẫu Dễ 2] Hỗ trợ trả lời 2 câu hỏi người chơi mới.",
        "[Mẫu Dễ 3] Chụp ảnh cùng 1 thành viên STAFF khác.",
        "[Mẫu Dễ 4] Hoàn thành 1 chuyến giao hàng cơ bản.",
    ],
    "hard": [
        "[Mẫu Khó 1] Hoàn thành 5 lượt hỗ trợ (hrep) hợp lệ trong ngày.",
        "[Mẫu Khó 2] Tham gia hỗ trợ điều phối 1 hoạt động cộng đồng.",
        "[Mẫu Khó 3] Chụp ảnh tổng hợp 3 địa điểm sự kiện khác nhau.",
        "[Mẫu Khó 4] Hỗ trợ giải quyết 3 thắc mắc luật server.",
    ],
    "super_hard": [
        "[Mẫu Siêu Khó 1] Hoàn thành 12 lượt hỗ trợ (hrep) hợp lệ trong ngày.",
        "[Mẫu Siêu Khó 2] Tổ chức hoặc đồng tổ chức 1 mini-game cho thành viên.",
        "[Mẫu Siêu Khó 3] Ghi nhận và báo cáo đầy đủ 3 tình huống hỗ trợ phức tạp.",
        "[Mẫu Siêu Khó 4] Online hỗ trợ liên tục trong khung giờ cao điểm.",
        "[Mẫu Siêu Khó 5] Hướng dẫn thành công 2 thành viên mới hoàn thiện hồ sơ.",
    ],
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
    return name.strip().lower()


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
        self.active_missions: dict[str, ActiveMission] = {}  # keyed by str(user_id)
        self.cooldowns: dict[str, float] = {}  # str(user_id) -> unix timestamp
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
        for k, v in (raw.get("active_missions") or {}).items():
            self.active_missions[k] = ActiveMission(
                mission_id=str(v["mission_id"]),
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
            )
        self.cooldowns = {
            str(k): float(v) for k, v in (raw.get("cooldowns") or {}).items()
        }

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

    def get_player_points(self, character_name: str) -> float:
        key = normalize_player_key(character_name)
        player = self.players.get(key)
        return player.points if player else 0.0

    def get_cooldown_remaining(self, user_id: int, now_ts: float | None = None) -> int:
        """Return remaining cooldown seconds for a Discord user (0 if ready)."""
        until = self.cooldowns.get(str(user_id), 0.0)
        current_ts = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
        remaining = int(round(until - current_ts))
        return max(0, remaining)

    def get_active_mission(self, user_id: int) -> ActiveMission | None:
        return self.active_missions.get(str(user_id))

    def find_mission_by_id(self, mission_id: str) -> ActiveMission | None:
        for mission in self.active_missions.values():
            if mission.mission_id == mission_id:
                return mission
        return None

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
        """Roll random tasks + reward for a tier and attach an offered mission."""
        if str(user_id) in self.active_missions:
            raise ValueError("User already has an active mission")
        if self.get_cooldown_remaining(user_id, now_ts=now_ts) > 0:
            raise ValueError("User is on cancel cooldown")

        info = TIER_INFO[tier]
        pool = MISSION_POOLS[tier]
        count = min(info["task_count"], len(pool))
        tasks = random.sample(pool, k=count)
        reward_pool = REWARD_POOLS.get(tier) or []
        reward = random.choice(reward_pool) if reward_pool else ""
        current = now or now_vn()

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
        )
        self.active_missions[str(user_id)] = mission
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
    ) -> ActiveMission | None:
        return await self.submit_proofs(user_id, [image_url])

    async def submit_proofs(
        self,
        user_id: int,
        image_urls: list[str],
    ) -> ActiveMission | None:
        mission = self.get_active_mission(user_id)
        cleaned = [u for u in image_urls if u]
        if mission is None or not cleaned or mission.status not in ("accepted", "rejected", "pending_review"):
            return None
        mission.proof_urls.extend(cleaned)
        mission.status = "pending_review"
        mission.reject_reason = None
        await self.save()
        return mission

    async def approve_mission(self, mission_id: str) -> tuple[ActiveMission, PlayerStats] | None:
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

        self.active_missions.pop(str(mission.user_id), None)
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
        now_ts: float | None = None,
    ) -> ActiveMission | None:
        """Cancel a pending-review mission directly by a manager with a reason."""
        mission = self.find_mission_by_id(mission_id)
        if mission is None or mission.status != "pending_review":
            return None
        removed = self.active_missions.pop(str(mission.user_id), None)
        if removed is None:
            return None
        removed.reject_reason = reason.strip() or "Bị quản lí hủy nhiệm vụ"
        current_ts = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
        self.cooldowns[str(removed.user_id)] = current_ts + CANCEL_COOLDOWN_SECONDS
        await self.save()
        return removed

    async def cancel_mission(
        self,
        user_id: int,
        now_ts: float | None = None,
        *,
        mission_id: str | None = None,
    ) -> ActiveMission | None:
        existing = self.active_missions.get(str(user_id))
        if existing is None:
            return None
        if mission_id is not None and existing.mission_id != mission_id:
            return None
        mission = self.active_missions.pop(str(user_id), None)
        if mission is None:
            return None
        current_ts = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
        self.cooldowns[str(user_id)] = current_ts + CANCEL_COOLDOWN_SECONDS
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
        "2. **Nhiệm vụ Khó** — Vừa phải *(10–45 phút)* · **`+2 điểm`**\n"
        "3. **Nhiệm vụ Siêu khó** — Độ khó cao *(1–2 tiếng)* · **`+6 điểm`**\n\n"
        "### ⚠️ Lưu ý quan trọng\n"
        "- Chỉ được nhận **1 nhiệm vụ duy nhất** mỗi lần. Nếu hủy, cần chờ **10 phút** mới có thể nhận nhiệm vụ mới.\n"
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
            "\n\n> 📸 **Nộp bằng chứng:** Hoàn thành nhiệm vụ, chụp ảnh rõ nét rồi dùng lệnh `/nopanh`.\n"
            "-# Tối đa 10 ảnh/lần · Có thể dùng `/nopanh` nhiều lần liên tiếp để cộng dồn không giới hạn ảnh (chỉ mình bạn thấy)."
        )
    else:
        text += "\n\n-# Bấm **XÁC NHẬN** để nhận làm nhiệm vụ, hoặc **HỦY BỎ** (chờ 10 phút trước khi nhận lại)."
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
