"""Ticket-style SA-MP Exam & Practice system using Private Threads and 1-2 call Gemini JSON."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import discord

from src.events import is_valid_ingame_name, normalize_character_name
from src.samp_rules import (
    MAX_PRACTICE_ERRORS_PER_SCENARIO,
    MAX_PRACTICE_RULES,
    MAX_PRACTICE_SCENARIOS,
    MAX_PRACTICE_SUBJECTS,
    MIN_PRACTICE_SUBJECTS,
    PRACTICE_DIFFICULTY_SPECS,
    RULES_BY_CODE,
    SECONDS_PER_SCENARIO_ERROR,
    ComputedExamScore,
    ExamModeConfig,
    GtaAeCommand,
    SampRule,
    build_advisors_exam_config,
    build_md_exam_config,
    build_practice_exam_config,
    build_support_exam_config,
    compute_exam_score,
    normalize_practice_difficulty,
    sample_game_commands,
    sample_rules,
    sample_scenario_rule_sets,
    sample_scenario_settings,
    sample_staff_traps,
    sample_subject_labels,
)
from src.utils import split_message

if TYPE_CHECKING:
    from src.bot import DiscordGeminiBot


logger = logging.getLogger(__name__)
VN_TZ = timezone(timedelta(hours=7))


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from Gemini output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected top-level JSON object.")
    return data


def can_access_exam_mode(
    user: Any,
    required_roles: tuple[str, ...],
) -> bool:
    """Strictly require one of ``required_roles`` for mock exams (empty = open to all)."""
    if not required_roles:
        return True
    roles = getattr(user, "roles", None) or ()
    user_role_names = [
        unicodedata.normalize("NFKC", (getattr(r, "name", "") or "")).strip().lower()
        for r in roles
    ]
    for req in required_roles:
        req_low = req.lower()
        if any(req_low in name for name in user_role_names):
            return True
    return False


def slugify_channel_part(text: str, *, fallback: str = "user", max_len: int = 40) -> str:
    """Convert a Vietnamese/Unicode display name into a clean Discord channel name segment."""
    replaced = text.replace("đ", "d").replace("Đ", "d")
    normalized = unicodedata.normalize("NFKD", replaced)
    ascii_only = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_only).strip("-").lower()
    return (slug[:max_len].strip("-") or fallback)


def format_exam_room_name(creator_name: str, mode_key: str, *, fallback_id: int = 0) -> str:
    """Format private exam room name as `#(ten-nguoi-tao)-(che-do)`."""
    mode_slug_map = {
        "support": "support",
        "md": "md",
        "advisors": "advisors",
        "practice": "luyen-tap",
    }
    creator_slug = slugify_channel_part(
        creator_name, fallback=str(fallback_id or "user"), max_len=45
    )
    mode_slug = mode_slug_map.get(mode_key, slugify_channel_part(mode_key, fallback="thi"))
    return f"{creator_slug}-{mode_slug}"[:90]


def format_exam_panel_text(*, ingame_name: str | None = None) -> str:
    """Render the concise plain-text 4-button SA-MP Exam / Practice panel."""
    name_line = f"-# Tên Ingame đã lưu: `{ingame_name}`\n" if ingame_name else ""
    return (
        "**LUYỆN TẬP / MÔ PHỎNG BÀI THI**\n"
        f"{name_line}"
        "1. Bài thi SUPPORT *(có Role Helper)*\n"
        "2. Bài thi Manager Department *(có Role Support)*\n"
        "3. Bài thi Advisors *(có Role Support)*\n"
        "4. Luyện tập"
    )


def _is_management_role(role: Any) -> bool:
    """Return True if a Discord Role belongs to management/leadership or has admin perms."""
    perms = getattr(role, "permissions", None)
    if perms is not None and (
        getattr(perms, "administrator", False) or getattr(perms, "manage_guild", False)
    ):
        return True
    name = unicodedata.normalize("NFKC", (getattr(role, "name", "") or "")).strip().lower()
    keywords = (
        "manager department",
        "quản lí",
        "quản lý",
        "ban lãnh đạo",
        "ban lanh dao",
        "lãnh đạo",
        "lanh dao",
        "leader",
        "owner",
        "admin",
        "founder",
        "director",
    )
    return any(kw in name for kw in keywords)


def build_ticket_overwrites(
    guild: discord.Guild,
    candidate: discord.Member | discord.User,
) -> dict[discord.Role | discord.Member | discord.Object, discord.PermissionOverwrite]:
    """Build private ticket channel permissions: hidden from @everyone, visible only to candidate & managers."""
    overwrites: dict[discord.Role | discord.Member | discord.Object, discord.PermissionOverwrite] = {
        guild.default_role: discord.PermissionOverwrite(view_channel=False),
        candidate: discord.PermissionOverwrite(
            view_channel=True,
            send_messages=True,
            read_message_history=True,
        ),
    }
    if guild.me is not None:
        overwrites[guild.me] = discord.PermissionOverwrite(
            view_channel=True,
            send_messages=True,
            read_message_history=True,
            manage_channels=True,
            manage_messages=True,
        )
    for role in guild.roles:
        if role.is_default():
            continue
        if _is_management_role(role):
            overwrites[role] = discord.PermissionOverwrite(
                view_channel=True,
                send_messages=True,
                read_message_history=True,
                manage_messages=True,
            )
    return overwrites


@dataclass
class GeneratedExamContent:
    """AI-generated Part 2 (SA-MP scenarios) + Part 3 (STAFF commands & cases) payload."""

    scenarios: list[dict[str, Any]] = field(default_factory=list)
    staff_commands: list[dict[str, Any]] = field(default_factory=list)
    staff_cases: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ExamSession:
    """Live runtime state for a single private-thread exam ticket."""

    session_id: str
    user_id: int
    user_display: str
    thread_id: int
    config: ExamModeConfig
    asked_rules: list[SampRule]
    scenario_rule_sets: list[list[SampRule]]
    scenario_subject_labels: list[tuple[str, ...]] = field(default_factory=list)
    started_at: datetime = field(default_factory=lambda: datetime.now(VN_TZ))
    accepting_answers: bool = False
    current_stage: str = "init"  # "rules" | "scenarios" | "staff" | "done"
    current_scenario_index: int | None = None
    stage_answers: dict[str, list[str]] = field(
        default_factory=lambda: {"rules": [], "scenarios": [], "staff": []}
    )
    step_done_event: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: bool = False
    generated_content: GeneratedExamContent | None = None
    exam_knowledge_context: str = ""
    include_reserve_staff: bool = True
    task: asyncio.Task[Any] | None = None


EXAM_GEN_SYSTEM_INSTRUCTION = (
    "Bạn là hội đồng ra đề thi SA-MP & Nghiệp vụ STAFF của server GTA-AE.\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1. CHỈ trả về JSON hợp lệ duy nhất, KHÔNG kèm giải thích ngoài JSON.\n"
    "2. Với TÌNH HUỐNG LUẬT SA-MP:\n"
    "   - Dùng các nhân vật A, B, C, D... và diễn đạt hành vi vi phạm bằng từ ngữ đời thường/đồng nghĩa/trái nghĩa tự nhiên, "
    "TUYỆT ĐỐI KHÔNG viết lộ mã luật (như DM, MG, CR, RK...) hay tên tiếng Anh trong đoạn văn đề bài.\n"
    "   - Đặt tình huống đúng vào bối cảnh địa điểm GTA-AE được chỉ định, và chứa ĐẦY ĐỦ, RÕ RÀNG đúng danh sách luật vi phạm được giao.\n"
    "   - Viết câu văn gọn gàng, rõ ý và tách từng diễn biến bằng dấu xuống dòng (`\\n`) để thí sinh dễ đọc, tránh viết thành một khối chữ dài dồn cục.\n"
    "3. Với NGHIỆP VỤ STAFF (Phần 3):\n"
    "   - TUYỆT ĐỐI KHÔNG sử dụng Nội quy Staff mã S01..S33 hay luật xử phạt CP/checkpoint/BKD.\n"
    "   - Câu hỏi về lệnh game BẮT BUỘC lấy đúng từ danh sách lệnh thật GTA-AE được cung cấp trong prompt (KHÔNG tự bịa lệnh ngoài danh sách).\n"
    "   - Tình huống STAFF phải gài bẫy thực tế theo đúng kịch bản bẫy được chỉ định, và ghi rõ `trap_point` (bẫy nằm ở đâu, thí sinh dễ sai điểm nào) để giám khảo chấm thật sắc bén.\n"
    "4. Nếu có khối [KỸ NĂNG & QUY TẮC BẮT BUỘC] từ /teachskill đi kèm, hãy tuân thủ đồng thời vẫn giữ nguyên cấu trúc JSON hợp lệ."
)

EXAM_GRADE_SYSTEM_INSTRUCTION = (
    "Bạn là giám khảo chấm thi SA-MP & Nghiệp vụ STAFF nghiêm túc, công bằng và nhất quán của server GTA-AE.\n"
    "CHỈ trả về JSON hợp lệ theo đúng schema được yêu cầu, KHÔNG thêm text ngoài JSON.\n"
    "Quy tắc chấm:\n"
    "- Phần Luật SA-MP: Đánh giá riêng `english_ok` (nêu đúng tên tiếng Anh hoặc chấp nhận lỗi chính tả nhỏ không đổi nghĩa) "
    "và `definition_ok` (giải thích đúng bản chất luật theo sổ tay GTA-AE). Nếu thí sinh bỏ trống hoặc không trả lời câu đó -> cả 2 đều false.\n"
    "- Phần Tình huống SA-MP: Chỉ liệt kê các mã luật trong `matched_codes` nếu thí sinh thực sự chỉ ra đúng mã luật đó trong bài làm cho tình huống tương ứng (có thể chấp nhận viết tên tiếng Anh đúng của mã đó).\n"
    "- Phần Nghiệp vụ STAFF: So khớp câu lệnh với đúng đáp án lệnh thật GTA-AE; với tình huống STAFF, đối chiếu chặt chẽ với `rubric` và `trap_point` (bẫy đã gài) — "
    "nếu thí sinh dính bẫy hoặc trả lời sơ sài thì trừ điểm rõ ràng và chỉ đích danh cái bẫy họ bị dính trong `note`. "
    "Cho `score_ratio` từ 0.0 đến 1.0 (0.0 = bỏ trống/sai hẳn; 0.25 = sơ sài/dính bẫy nặng; 0.5 = đúng nửa; 0.75 = khá tốt nhưng chưa xử lý triệt để bẫy; 1.0 = xuất sắc, nhận diện và hóa giải đúng bẫy). "
    "TUYỆT ĐỐI KHÔNG yêu cầu thí sinh trích mã Luật S01..S33 hay CP trong nhận xét.\n"
    "- Giữ mỗi `note` ngắn gọn, đi thẳng vào trọng tâm (1 câu tiếng Việt ≤ 130 ký tự)."
)


_CHAR_LABEL_RE = re.compile(r"(?<![\w/*`\-])([A-E])(?![\w/*`\-])")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bVD)(?<!\bTP)(?<!\bMr)(?<!\bMs)(?<!\bM)(?<!\d)(?<=[.!?])\s+(?=[\"\“A-ZÀ-Ỹ])"
)


def format_readable_scenario_text(
    raw_text: str,
    *,
    bold_characters: bool = True,
    numbered_beats: bool = True,
    subject_labels: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Break dense scenario prose into airy, scannable blockquote beats with bolded characters."""
    cleaned = (raw_text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return "> *(Không có nội dung tình huống)*"

    raw_paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n+", cleaned)
        if p.strip()
    ]

    beats: list[str] = []
    for para in raw_paragraphs:
        # Remove leading bullet/number if AI already added one
        para = re.sub(r"^(?:[-*•▸🔹]|\d+[.)])\s+", "", para).strip()
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        if not sentences:
            continue
        buf = ""
        for sent in sentences:
            if not buf:
                buf = sent
            elif len(buf) + len(sent) + 1 <= 155:
                buf = f"{buf} {sent}"
            else:
                beats.append(buf)
                buf = sent
        if buf:
            beats.append(buf)

    if subject_labels:
        escaped = "|".join(re.escape(lbl.strip()) for lbl in subject_labels if lbl and lbl.strip())
        char_re = (
            re.compile(rf"(?<![\w/*`\-])({escaped})(?![\w/*`\-])")
            if escaped
            else _CHAR_LABEL_RE
        )
    else:
        char_re = _CHAR_LABEL_RE

    formatted_beats: list[str] = []
    for idx, beat in enumerate(beats, start=1):
        display_beat = char_re.sub(r"**\1**", beat) if bold_characters else beat
        if numbered_beats and len(beats) > 1:
            formatted_beats.append(f"> **[{idx}]** {display_beat}")
        else:
            formatted_beats.append(f"> {display_beat}")
    return "\n\n".join(formatted_beats)


def _split_embed_text(text: str, max_length: int = 3800) -> list[str]:
    """Split text cleanly for Discord Embed descriptions (up to 4096 chars per embed)."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_length:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > max_length:
        window = remaining[:max_length]
        split_at = window.rfind("\n\n")
        if split_at < max_length // 2:
            split_at = window.rfind("\n")
        if split_at < max_length // 2:
            split_at = window.rfind(" ")
        if split_at <= 0:
            split_at = max_length
        chunk = remaining[:split_at].rstrip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


_ROOM_OWNER_RE = re.compile(r"\(ID:\s*(\d+)\)")
_ROOM_DONE_RE = re.compile(r"\|\s*DONE:(\d+)")
FINISHED_ROOM_TTL_SECONDS = 3600  # Auto-delete graded exam rooms after 1 hour
ROOM_CLEANUP_INTERVAL_SECONDS = 300  # Sweep every 5 minutes (survives restarts)


def resolve_exam_category(
    guild: discord.Guild,
    category_id: int | None,
    category_name: str = "PHÒNG MÔ PHỔNG",
) -> discord.CategoryChannel | None:
    """Find the target category (`PHÒNG MÔ PHỔNG`) by ID first, then by normalized name."""
    categories = list(getattr(guild, "categories", None) or ())
    if category_id is not None:
        for cat in categories:
            if getattr(cat, "id", None) == category_id:
                return cat
        getter = getattr(guild, "get_channel", None)
        if callable(getter):
            ch = getter(category_id)
            if isinstance(ch, discord.CategoryChannel):
                return ch

    target_norm = unicodedata.normalize("NFKC", (category_name or "")).strip().lower()
    if target_norm:
        for cat in categories:
            cat_norm = unicodedata.normalize("NFKC", (getattr(cat, "name", "") or "")).strip().lower()
            if cat_norm == target_norm or target_norm in cat_norm:
                return cat
    return None


def find_existing_exam_channel(
    guild: discord.Guild,
    user_id: int,
) -> discord.TextChannel | None:
    """Check if the user already has an open exam room in the server (even after exam finish/restart)."""
    marker = f"(ID: {user_id})"
    for ch in getattr(guild, "text_channels", None) or ():
        topic = getattr(ch, "topic", None) or ""
        if topic.startswith("Phòng thi") and marker in topic:
            return ch
    return None


def extract_room_owner_id(channel: Any) -> int | None:
    """Extract the creator's Discord user ID from an exam room's channel topic."""
    topic = getattr(channel, "topic", None) or ""
    match = _ROOM_OWNER_RE.search(topic)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def extract_room_done_timestamp(channel: Any) -> int | None:
    """Return Unix timestamp when grading completed for an exam room, or None if not finished."""
    topic = getattr(channel, "topic", None) or ""
    if not topic.startswith("Phòng thi"):
        return None
    match = _ROOM_DONE_RE.search(topic)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


class ExamManager:
    """Coordinates private exam tickets, anti-cheat answer snapshots, AI gen/grading, and #log-ai."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        self.bot = bot
        self._active_by_user: dict[int, ExamSession] = {}
        self._active_by_thread: dict[int, ExamSession] = {}
        self._starting_users: set[int] = set()
        self._cleanup_task: asyncio.Task[Any] | None = None

    def start_cleanup_loop(self) -> None:
        """Start background sweeper that deletes graded exam rooms older than 1 hour."""
        if self._cleanup_task is not None and not self._cleanup_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _sweeper() -> None:
            while True:
                try:
                    await self.sweep_expired_finished_rooms()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("Exam room cleanup sweep failed", exc_info=True)
                await asyncio.sleep(ROOM_CLEANUP_INTERVAL_SECONDS)

        self._cleanup_task = loop.create_task(_sweeper())

    async def sweep_expired_finished_rooms(self, *, now_unix: int | None = None) -> int:
        """Delete any graded exam TextChannel whose `DONE:<ts>` is >= 1 hour old."""
        now_ts = int(time.time()) if now_unix is None else now_unix
        deleted = 0
        for guild in getattr(self.bot, "guilds", None) or ():
            for ch in list(getattr(guild, "text_channels", None) or ()):
                if ch.id in self._active_by_thread:
                    continue
                done_ts = extract_room_done_timestamp(ch)
                if done_ts is None:
                    continue
                if now_ts - done_ts >= FINISHED_ROOM_TTL_SECONDS:
                    try:
                        await ch.delete(reason="Tự động xóa phòng thi sau 1 giờ hoàn tất chấm điểm")
                        deleted += 1
                    except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                        pass
        if deleted:
            logger.info("Auto-deleted %d expired finished exam room(s)", deleted)
        return deleted

    async def _schedule_auto_delete(
        self, channel: discord.TextChannel, delay_seconds: int = FINISHED_ROOM_TTL_SECONDS
    ) -> None:
        """Sleep ``delay_seconds`` then delete the finished exam channel if still open."""
        try:
            await asyncio.sleep(delay_seconds)
            await channel.delete(reason="Tự động xóa phòng thi sau 1 giờ hoàn tất chấm điểm")
        except (discord.NotFound, discord.Forbidden, discord.HTTPException, asyncio.CancelledError):
            pass

    @property
    def active_threads(self) -> set[int]:
        return set(self._active_by_thread.keys())

    def get_user_session(self, user_id: int) -> ExamSession | None:
        return self._active_by_user.get(user_id)

    def record_thread_message(self, message: discord.Message) -> bool:
        """Capture candidate answers in real time inside active exam threads (anti-edit snapshot).

        Returns True if the message belongs to an active exam thread (so AI chat won't reply).
        """
        session = self._active_by_thread.get(message.channel.id)
        if session is None:
            return False
        if (
            session.accepting_answers
            and message.author.id == session.user_id
            and session.current_stage in session.stage_answers
        ):
            content = (message.content or "").strip()
            if content:
                if session.current_stage == "scenarios" and session.current_scenario_index is not None:
                    content = f"[Tình huống {session.current_scenario_index}]: {content}"
                session.stage_answers[session.current_stage].append(content)
        return True

    def _cleanup_session(self, session: ExamSession) -> None:
        self._active_by_user.pop(session.user_id, None)
        self._active_by_thread.pop(session.thread_id, None)

    async def start_exam(
        self,
        interaction: discord.Interaction,
        config: ExamModeConfig,
    ) -> None:
        """Validate strict role requirement & concurrency, create private ticket channel, and start exam."""
        if not can_access_exam_mode(interaction.user, config.required_roles):
            req_text = " / ".join(r.title() for r in config.required_roles)
            await interaction.response.send_message(
                f"Bạn không đủ điều kiện! Phải có Role **{req_text}** mới có thể tham gia **{config.display_name}**.\n"
                "-# Bạn vẫn có thể chọn **4. Luyện tập** (không yêu cầu Role).",
                ephemeral=True,
            )
            return

        existing = self._active_by_user.get(interaction.user.id)
        if existing is not None:
            await interaction.response.send_message(
                f"Mỗi người chỉ được tạo **1 phòng**! Bạn đang có phòng thi mở tại <#{existing.thread_id}>.\n"
                "Hãy hoàn thành hoặc đóng/xóa phòng cũ trước khi tạo phòng mới.",
                ephemeral=True,
            )
            return

        channel = interaction.channel
        guild = interaction.guild
        if not isinstance(channel, discord.TextChannel) or guild is None:
            await interaction.response.send_message(
                "Chỉ có thể mở phòng thi từ một kênh văn bản trong server.",
                ephemeral=True,
            )
            return

        existing_room = find_existing_exam_channel(guild, interaction.user.id)
        if existing_room is not None:
            await interaction.response.send_message(
                f"Mỗi người chỉ được tạo **1 phòng**! Bạn vẫn đang có phòng thi tại {existing_room.mention}.\n"
                "Hãy bấm **Đóng & Xóa phòng thi** ở phòng cũ trước khi mở phòng mới.",
                ephemeral=True,
            )
            return

        if interaction.user.id in self._starting_users:
            await interaction.response.send_message(
                "Phòng thi của bạn đang được khởi tạo, vui lòng chờ vài giây...",
                ephemeral=True,
            )
            return

        self._starting_users.add(interaction.user.id)
        await interaction.response.defer(ephemeral=True, thinking=True)

        try:
            # Resolve character name bound to Discord account (must contain _)
            char_name = self.bot.event_store.get_user_character_name(interaction.user.id)
            if not char_name or not is_valid_ingame_name(char_name):
                await interaction.followup.send(
                    "Bạn chưa đăng ký **tên Ingame có dấu `_`** (VD: `Tran_Nguyen_Khoi`). "
                    "Hãy gõ lại `/thithu` để nhập tên Ingame trước nhé!",
                    ephemeral=True,
                )
                return
            display_label = char_name
            room_name = format_exam_room_name(
                display_label, config.mode_key, fallback_id=interaction.user.id
            )

            target_category = (
                resolve_exam_category(
                    guild,
                    self.bot.config.exam_category_id,
                    self.bot.config.exam_category_name,
                )
                or channel.category
            )

            exam_channel: discord.TextChannel | discord.Thread | None = None
            overwrites = build_ticket_overwrites(guild, interaction.user)
            try:
                exam_channel = await guild.create_text_channel(
                    name=room_name,
                    category=target_category,
                    overwrites=overwrites,
                    topic=f"Phòng thi {config.display_name} của {display_label} (ID: {interaction.user.id})",
                    reason=f"Tạo phòng thi riêng {config.display_name} cho {display_label}",
                )
            except (discord.Forbidden, discord.HTTPException):
                logger.warning(
                    "Could not create private ticket text channel; falling back to private thread",
                    exc_info=True,
                )
                try:
                    thread = await channel.create_thread(
                        name=room_name,
                        type=discord.ChannelType.private_thread,
                        auto_archive_duration=60,
                        invitable=False,
                        reason=f"Phòng thi thử {config.display_name} cho {display_label}",
                    )
                    try:
                        await thread.add_user(interaction.user)
                    except discord.HTTPException:
                        pass
                    exam_channel = thread
                except Exception:
                    logger.exception("Failed to create private exam ticket channel or private thread")
                    await interaction.followup.send(
                        "Bot chưa đủ quyền tạo mục chat riêng. Hãy cấp quyền **Manage Channels** (hoặc **Create Private Threads**) cho bot rồi thử lại nhé.",
                        ephemeral=True,
                    )
                    return

            asked_rules = sample_rules(config.num_rules)
            scenario_sets = sample_scenario_rule_sets(
                config.scenario_error_counts, complexity=config.scenario_complexity
            )
            subject_label_sets = (
                [sample_subject_labels(config.scenario_subject_count) for _ in scenario_sets]
                if config.scenario_subject_count is not None
                else []
            )

            session = ExamSession(
                session_id=uuid.uuid4().hex[:8],
                user_id=interaction.user.id,
                user_display=display_label,
                thread_id=exam_channel.id,
                config=config,
                asked_rules=asked_rules,
                scenario_rule_sets=scenario_sets,
                scenario_subject_labels=subject_label_sets,
                include_reserve_staff=not config.staff_is_optional_reserve,
            )
            self._active_by_user[interaction.user.id] = session
            self._active_by_thread[exam_channel.id] = session

            await interaction.followup.send(
                f"Đã mở mục chat riêng **{config.display_name}** (chỉ bạn và Quản lí trở lên thấy) tại {exam_channel.mention}!",
                ephemeral=True,
            )

            session.task = asyncio.create_task(self._run_exam_flow(exam_channel, session))
        except Exception:
            logger.exception("Unexpected error while starting exam for user %s", interaction.user.id)
            try:
                await interaction.followup.send(
                    "Đã xảy ra lỗi khi mở phòng thi. Vui lòng thử bấm lại sau vài giây.",
                    ephemeral=True,
                )
            except discord.HTTPException:
                pass
        finally:
            self._starting_users.discard(interaction.user.id)

    async def _generate_exam_content(self, session: ExamSession) -> GeneratedExamContent:
        """Generate all Part 2 scenarios + Part 3 STAFF tasks in ONE Gemini JSON call using /teachskill + real GTA-AE commands."""
        cfg = session.config
        needs_scenarios = bool(session.scenario_rule_sets)
        needs_staff = cfg.staff_command_count > 0 or bool(cfg.staff_cases)
        if not needs_scenarios and not needs_staff:
            return GeneratedExamContent()

        prompt_lines = [
            f"Hãy tạo đề thi cho chế độ: {cfg.display_name} (mức độ tình huống: {cfg.scenario_complexity}).",
            "Trả về ĐÚNG 1 đối tượng JSON với cấu trúc:",
            "{",
            '  "scenarios": [{"index": 1, "text": "đoạn văn tình huống dùng A, B, C... KHÔNG viết mã luật", "expected_codes": ["DM", "MG"]}],',
            '  "staff_commands": [{"index": 1, "question": "câu hỏi lệnh game thực tế GTA-AE", "answer_key": "đáp án chuẩn ngắn gọn"}],',
            '  "staff_cases": [{"case_index": 1, "story": "tình huống nghiệp vụ STAFF thực tế (80-140 từ, có yếu tố gây nhiễu, KHÔNG dùng Luật S01..S33 hay CP)", "trap_point": "giải thích ngắn cái bẫy được gài trong tình huống/câu hỏi cuối", "questions": [{"label": "a", "question": "...", "rubric": "ý cần đạt"}]}]',
            "}",
            "",
        ]

        if needs_scenarios:
            locations = sample_scenario_settings(len(session.scenario_rule_sets))
            prompt_lines.append("=== YÊU CẦU PHẦN 2: TÌNH HUỐNG LUẬT SA-MP ===")
            complexity_hint = {
                "complex": (
                    "Bậc ADVISORS: Viết đoạn văn DÀI, ngữ cảnh lộn xộn nhiều nhân vật A/B/C/D/E. "
                    "Chèn thêm 1-2 hành động 'mồi nhử' HỢP LỆ (VD: đã dùng /md trước khi bắn hoặc dừng đủ 30 giây sau va chạm) "
                    "để kiểm tra kỹ năng đọc hiểu nhanh và tránh bắt oan."
                ),
                "tiered": (
                    "Bậc M.D: Tình huống 1 ở mức vừa, rõ mạch; Tình huống 2 dài, dày đặc lỗi đan xen nhiều luật nâng cao để phân hóa trình độ."
                ),
                "practice_easy": (
                    "LUYỆN TẬP MỨC DỄ (2 chủ thể, KHÔNG trộn lẫn): Viết tình huống mạch lạc, rõ ràng, tách bạch từng hành vi vi phạm "
                    "theo trình tự thời gian tuyến tính giữa đúng 2 chủ thể được chỉ định. TUYỆT ĐỐI KHÔNG trộn lẫn tương tác chéo hay gây nhiễu phức tạp, "
                    "giúp thí sinh dễ nhận biết ai vi phạm lỗi gì."
                ),
                "practice_medium": (
                    "LUYỆN TẬP MỨC TRUNG BÌNH (trên 2 chủ thể, TRỘN LẪN NHẸ): Có yếu tố trộn lẫn tương tác ở mức vừa phải giữa các chủ thể được chỉ định — "
                    "các hành động xen kẽ và có liên kết qua lại giữa các nhân vật (có thể kèm 1 hành động hợp lệ nhẹ) để thí sinh cần đọc kỹ mới tách đúng từng lỗi."
                ),
                "practice_hard": (
                    "LUYỆN TẬP MỨC KHÓ (trên 4 chủ thể, TRỘN LẪN NHIỀU): Có yếu tố TRỘN LẪN NHIỀU trong cùng 1 tình huống — "
                    "tất cả các chủ thể tương tác chồng chéo, đảo vai người vi phạm và nạn nhân liên tục, nhiều lỗi đan xen trong cùng một chuỗi sự kiện hỗn loạn "
                    "kèm 1-2 hành động 'mồi nhử' HỢP LỆ (VD: đã /md trước khi bắn hoặc dừng đủ 30 giây sau va chạm) để thử thách khả năng phân tích sâu."
                ),
            }.get(
                cfg.scenario_complexity,
                "Bậc SUPPORT / LUYỆN TẬP: Viết mạch lạc, tự nhiên bằng tiếng Việt, diễn đạt bằng từ đồng nghĩa/đời thường không lộ từ khóa gốc.",
            )
            prompt_lines.append(complexity_hint)
            for idx, rule_list in enumerate(session.scenario_rule_sets, start=1):
                loc = locations[idx - 1]
                codes_desc = "; ".join(
                    f"{r.code} ({r.english}: {r.definition})" for r in rule_list
                )
                subj_labels = (
                    session.scenario_subject_labels[idx - 1]
                    if idx - 1 < len(session.scenario_subject_labels)
                    else ()
                )
                subj_clause = (
                    f" | BẮT BUỘC dùng ĐÚNG {len(subj_labels)} chủ thể theo quy luật chữ cái: {', '.join(subj_labels)} "
                    f"(không tự đặt tên hay chữ cái khác ngoài {', '.join(subj_labels)})"
                    if subj_labels
                    else ""
                )
                prompt_lines.append(
                    f"- Tình huống {idx} (Bối cảnh: {loc}{subj_clause}): BẮT BUỘC chứa ĐÚNG {len(rule_list)} lỗi vi phạm sau "
                    f"(giữ nguyên expected_codes): {codes_desc}"
                )
        else:
            prompt_lines.append("Để `scenarios`: []")

        if needs_staff:
            all_commands = (
                self.bot.get_all_game_commands()
                if hasattr(self.bot, "get_all_game_commands")
                else None
            )
            picked_cmds: list[GtaAeCommand] = sample_game_commands(
                cfg.staff_command_count, commands=all_commands
            )
            picked_traps = sample_staff_traps(len(cfg.staff_cases))
            prompt_lines.append("\n=== YÊU CẦU PHẦN 3: NGHIỆP VỤ STAFF ===")
            if picked_cmds:
                cmd_style = (
                    "Hỏi theo dạng TÌNH HUỐNG VẬN DỤNG thực tế (mô tả nhu cầu người chơi rồi hỏi phải dùng lệnh nào / điều kiện kèm theo là gì)"
                    if cfg.mode_key == "advisors"
                    else "Hỏi rõ ràng về công dụng, cách dùng hoặc tình huống áp dụng của đúng lệnh được chỉ định (không tiết lộ tên lệnh nếu đang hỏi ngược 'dùng lệnh gì')"
                )
                prompt_lines.append(f"- Tạo ĐÚNG {len(picked_cmds)} câu hỏi lệnh game GTA-AE ({cmd_style}) dựa trên các lệnh thật sau:")
                for c_i, cmd in enumerate(picked_cmds, start=1):
                    prompt_lines.append(
                        f"  + Câu lệnh {c_i}: `{cmd.command}` — {cmd.meaning}"
                    )
            for c_idx, case_spec in enumerate(cfg.staff_cases, start=1):
                trap_hint = picked_traps[c_idx - 1]
                subs_desc = ", ".join(
                    f"ý {q.label}) ({q.points}đ - {q.difficulty})" for q in case_spec.sub_questions
                )
                prompt_lines.append(
                    f"- Tình huống STAFF #{c_idx} ({case_spec.title}): gồm các câu hỏi {subs_desc}. "
                    f"Kịch bản gài bẫy bắt buộc lồng ghép: {trap_hint} "
                    "Bắt buộc điền `trap_point` nêu rõ điểm gài bẫy. TUYỆT ĐỐI KHÔNG dùng mã nội quy S01..S33 hay xử phạt CP/BKD."
                )
        else:
            picked_cmds = []
            prompt_lines.append("Để `staff_commands`: [] và `staff_cases`: []")

        # Pull a compact, auto-filtered /teach reference block (<=4500 chars) and cache it on the session
        # so both generation and grading stay fast, safe from internal S01..S33/help tables, and low-TPM.
        exam_keywords: list[str] = [cfg.mode_key, "job", "lệnh", "staff", "server", "gta-ae"]
        exam_keywords.extend(cmd.command for cmd in picked_cmds)
        knowledge_store = getattr(self.bot, "knowledge_store", None)
        exam_kb = ""
        if knowledge_store is not None and hasattr(knowledge_store, "build_exam_prompt_section"):
            exam_kb = knowledge_store.build_exam_prompt_section(keywords=exam_keywords).strip()
        session.exam_knowledge_context = exam_kb
        if exam_kb:
            prompt_lines.append("")
            prompt_lines.append(exam_kb)

        raw = await self.bot.ai_service.generate_exam_json(
            "\n".join(prompt_lines),
            system_instruction=EXAM_GEN_SYSTEM_INSTRUCTION,
            include_knowledge=False,
            include_skills=True,
        )
        parsed = extract_json_object(raw)

        scenarios = list(parsed.get("scenarios") or [])
        # Enforce exact expected_codes from our Python-sampled ground truth
        for idx, rule_list in enumerate(session.scenario_rule_sets):
            expected = [r.code for r in rule_list]
            if idx < len(scenarios) and isinstance(scenarios[idx], dict):
                scenarios[idx]["index"] = idx + 1
                scenarios[idx]["expected_codes"] = expected

        return GeneratedExamContent(
            scenarios=scenarios,
            staff_commands=list(parsed.get("staff_commands") or []),
            staff_cases=list(parsed.get("staff_cases") or []),
        )

    async def _grade_exam(self, session: ExamSession) -> ComputedExamScore:
        """Grade the entire exam in ONE Gemini JSON call, then compute exact scores in Python."""
        cfg = session.config
        gen = session.generated_content or GeneratedExamContent()
        include_staff = session.include_reserve_staff and (
            cfg.staff_command_count > 0 or bool(cfg.staff_cases)
        )

        rules_answer = "\n".join(session.stage_answers["rules"]).strip() or "(Thí sinh không trả lời)"
        scenarios_answer = "\n".join(session.stage_answers["scenarios"]).strip() or "(Thí sinh không trả lời)"
        staff_answer = "\n".join(session.stage_answers["staff"]).strip() or "(Thí sinh không trả lời)"

        prompt_parts = [
            f"Hãy chấm bài thi chế độ: {cfg.display_name}.",
            "Trả về ĐÚNG 1 JSON theo schema:",
            "{",
            '  "rules": [{"code": "CR", "english_ok": true, "definition_ok": false, "note": "nhận xét ngắn"}],',
            '  "scenarios": [{"index": 1, "matched_codes": ["DM"], "note": "nhận xét ngắn"}],',
            '  "staff_commands": [{"index": 1, "score_ratio": 1.0, "note": "nhận xét ngắn"}],',
            '  "staff_cases": [{"case_index": 1, "sub_scores": [{"label": "a", "score_ratio": 0.75, "note": "nhận xét ngắn"}]}],',
            '  "overall_comment": "nhận xét tổng quát 1-2 câu về điểm mạnh và điểm cần cải thiện"',
            "}",
            "",
        ]

        if session.asked_rules:
            prompt_parts.append("=== PHẦN 1: ĐÁP ÁN CHUẨN LUẬT SA-MP ===")
            for r in session.asked_rules:
                prompt_parts.append(f"- {r.code} | Tiếng Anh: {r.english} | Định nghĩa: {r.definition}")
            prompt_parts.append(f"BÀI LÀM PHẦN 1 CỦA THÍ SINH:\n{rules_answer}\n")

        if session.scenario_rule_sets:
            prompt_parts.append("=== PHẦN 2: ĐỀ & ĐÁP ÁN TÌNH HUỐNG SA-MP ===")
            for idx, rule_list in enumerate(session.scenario_rule_sets, start=1):
                sc_text = (
                    gen.scenarios[idx - 1].get("text", "")
                    if idx - 1 < len(gen.scenarios)
                    else ""
                )
                codes = [r.code for r in rule_list]
                prompt_parts.append(f"- Tình huống {idx}: {sc_text}\n  Đáp án bắt buộc: {codes}")
            prompt_parts.append(f"BÀI LÀM PHẦN 2 CỦA THÍ SINH:\n{scenarios_answer}\n")

        if include_staff:
            prompt_parts.append("=== PHẦN 3: ĐỀ & RUBRIC NGHIỆP VỤ STAFF ===")
            for idx, cmd in enumerate(gen.staff_commands[: cfg.staff_command_count], start=1):
                prompt_parts.append(
                    f"- Câu lệnh {idx}: {cmd.get('question', '')} | Đáp án chuẩn: {cmd.get('answer_key', '')}"
                )
            for c_idx, case_data in enumerate(gen.staff_cases[: len(cfg.staff_cases)], start=1):
                prompt_parts.append(f"- Tình huống STAFF #{c_idx}: {case_data.get('story', '')}")
                trap_point = str(case_data.get("trap_point", "")).strip()
                if trap_point:
                    prompt_parts.append(f"  * Điểm gài bẫy cần kiểm tra (trap_point): {trap_point}")
                for q in case_data.get("questions") or []:
                    prompt_parts.append(
                        f"  + Ý {q.get('label', '')}): {q.get('question', '')} | Yêu cầu đạt: {q.get('rubric', '')}"
                    )
            prompt_parts.append(f"BÀI LÀM PHẦN 3 CỦA THÍ SINH:\n{staff_answer}\n")

        if session.exam_knowledge_context:
            prompt_parts.append(session.exam_knowledge_context)

        raw = await self.bot.ai_service.generate_exam_json(
            "\n".join(prompt_parts),
            system_instruction=EXAM_GRADE_SYSTEM_INSTRUCTION,
            include_knowledge=False,
            include_skills=True,
        )
        rubric = extract_json_object(raw)
        expected_codes = [[r.code for r in rlist] for rlist in session.scenario_rule_sets]
        return compute_exam_score(
            cfg,
            session.asked_rules,
            expected_codes,
            rubric,
            include_staff=include_staff,
        )

    async def _send_exam_embeds(
        self,
        thread: discord.TextChannel | discord.Thread,
        *,
        title: str,
        description: str,
        color: discord.Color,
        view: discord.ui.View | None = None,
        footer: str | None = None,
        fields: list[tuple[str, str, bool]] | None = None,
    ) -> discord.Message:
        """Send one or more consistent Discord Embeds (safely splitting >3800-char bodies)."""
        chunks = _split_embed_text(description, max_length=3800) or ["(Trống)"]
        last_msg: discord.Message | None = None
        for idx, chunk in enumerate(chunks):
            embed_title = title if idx == 0 else f"{title} (tiếp)"
            embed = discord.Embed(title=embed_title, description=chunk, color=color)
            if idx == 0 and fields:
                for fname, fval, finline in fields:
                    embed.add_field(name=fname, value=fval, inline=finline)
            is_last = idx == len(chunks) - 1
            if is_last and footer:
                embed.set_footer(text=footer)
            if is_last and view is not None:
                last_msg = await thread.send(embed=embed, view=view)
            else:
                last_msg = await thread.send(embed=embed)
        assert last_msg is not None
        return last_msg

    async def _wait_for_stage(
        self,
        thread: discord.TextChannel | discord.Thread,
        session: ExamSession,
        duration_seconds: int,
    ) -> None:
        """Wait until candidate submits early, cancels, or the countdown expires."""
        session.step_done_event.clear()
        warn_before = 30 if duration_seconds >= 90 else 0

        if warn_before > 0:
            try:
                await asyncio.wait_for(
                    session.step_done_event.wait(),
                    timeout=duration_seconds - warn_before,
                )
                return
            except asyncio.TimeoutError:
                if session.cancelled:
                    return
                try:
                    warn_embed = discord.Embed(
                        title="CẢNH BÁO THỜI GIAN",
                        description="Còn **30 giây** nữa là hết giờ phần này, hãy gửi nốt câu trả lời!",
                        color=discord.Color.gold(),
                    )
                    await thread.send(embed=warn_embed)
                except discord.HTTPException:
                    pass
                try:
                    await asyncio.wait_for(session.step_done_event.wait(), timeout=warn_before)
                except asyncio.TimeoutError:
                    pass
        else:
            try:
                await asyncio.wait_for(session.step_done_event.wait(), timeout=max(5, duration_seconds))
            except asyncio.TimeoutError:
                pass

    async def _run_exam_flow(
        self, thread: discord.TextChannel | discord.Thread, session: ExamSession
    ) -> None:
        """Main lifecycle coroutine for one exam ticket (100% unified Embed cards)."""
        cfg = session.config
        gen_task: asyncio.Task[GeneratedExamContent] | None = None

        try:
            # Start pre-generating Part 2 + Part 3 in background immediately so there's 0 wait!
            if session.scenario_rule_sets or cfg.staff_command_count > 0 or cfg.staff_cases:
                gen_task = asyncio.create_task(self._generate_exam_content(session))

            intro_embed = discord.Embed(
                title=f"PHÒNG THI: {cfg.display_name.upper()}",
                description=(
                    f"• **Thí sinh:** <@{session.user_id}> (`{session.user_display}`)\n"
                    f"• **Mã phòng:** `{session.session_id}`\n\n"
                    "Hãy gõ câu trả lời trực tiếp tại phòng này. "
                    "Hết giờ bot sẽ tự động chốt đáp án ngay lập tức "
                    "*(chỉnh sửa tin nhắn sau khi hết giờ sẽ không được tính)*."
                ),
                color=discord.Color.blurple(),
            )
            await thread.send(embed=intro_embed)

            # ================= PART 1: SA-MP RULES =================
            if session.asked_rules:
                session.current_stage = "rules"
                session.accepting_answers = True
                end_unix = int(time.time()) + cfg.rule_seconds
                # Display rule codes in larger H3 rows (5 codes per line) so they are easy to read
                rule_rows: list[str] = []
                for start_i in range(0, len(session.asked_rules), 5):
                    row_codes = "  •  ".join(
                        f"`{r.code}`" for r in session.asked_rules[start_i : start_i + 5]
                    )
                    rule_rows.append(f"### {row_codes}")
                part1_desc = (
                    "### 📚 Nêu **Tên tiếng Anh** và **Định nghĩa** của các luật sau:\n\n"
                    + "\n".join(rule_rows)
                )
                part1_fields = [
                    ("⏱️ Thời gian", f"**{cfg.rule_seconds} giây**\nHết giờ <t:{end_unix}:R>", True),
                    (
                        "📊 Thang điểm",
                        "Đủ 2 ý: **`+0.25đ`**\nThiếu/sai 1 ý: **`+0.15đ`**\nSai cả 2: **`0đ`**",
                        True,
                    ),
                ]
                step_view = ExamStepView(self, session, label="✅ DONE sớm")
                msg_p1 = await self._send_exam_embeds(
                    thread,
                    title=f"PHẦN 1 — LUẬT SA-MP ({len(session.asked_rules)} CÂU · {cfg.max_rule_points:g} ĐIỂM)",
                    description=part1_desc,
                    color=discord.Color.from_rgb(52, 152, 219),
                    fields=part1_fields,
                    footer="Gõ câu trả lời trực tiếp tại phòng này • Bấm DONE sớm nếu làm xong trước giờ",
                    view=step_view,
                )
                await self._wait_for_stage(thread, session, cfg.rule_seconds)
                session.accepting_answers = False
                step_view.disable_all()
                try:
                    await msg_p1.edit(view=step_view)
                except discord.HTTPException:
                    pass
                if session.cancelled:
                    await self._handle_cancelled(thread, session)
                    return
                await thread.send(
                    embed=discord.Embed(
                        title="ĐÃ CHỐT PHẦN 1",
                        description=f"Đã ghi nhận **`{len(session.stage_answers['rules'])}`** tin nhắn bài làm Phần 1.",
                        color=discord.Color.green(),
                    )
                )

            # Wait for pre-generated Part 2/3 content if needed
            if gen_task is not None:
                if not gen_task.done():
                    await thread.send(
                        embed=discord.Embed(
                            title="ĐANG CHUẨN BỊ ĐỀ TIẾP THEO",
                            description="Bot đang tạo đề tình huống, vui lòng chờ vài giây...",
                            color=discord.Color.blurple(),
                        )
                    )
                try:
                    session.generated_content = await gen_task
                except Exception:
                    logger.exception("Failed to generate exam scenarios/staff content")
                    await thread.send(
                        embed=discord.Embed(
                            title="THÔNG BÁO HỆ THỐNG",
                            description="AI tạm thời gặp lỗi khi tạo đề tình huống. Bot sẽ chuyển sang chấm các phần bạn đã làm.",
                            color=discord.Color.orange(),
                        )
                    )
                    session.generated_content = GeneratedExamContent()

            gen = session.generated_content or GeneratedExamContent()

            # ================= PART 2: SA-MP SCENARIOS (ONE BY ONE: errors * 50s EACH) =================
            if session.scenario_rule_sets and gen.scenarios:
                session.current_stage = "scenarios"
                total_scenarios = len(gen.scenarios)
                for idx, sc in enumerate(gen.scenarios, start=1):
                    err_cnt = (
                        cfg.scenario_error_counts[idx - 1]
                        if idx - 1 < len(cfg.scenario_error_counts)
                        else len(sc.get("expected_codes") or [])
                    )
                    sc_seconds = max(50, err_cnt * SECONDS_PER_SCENARIO_ERROR)
                    session.current_scenario_index = idx
                    session.accepting_answers = True
                    end_unix = int(time.time()) + sc_seconds
                    before_count = len(session.stage_answers["scenarios"])

                    subj_labels = (
                        session.scenario_subject_labels[idx - 1]
                        if idx - 1 < len(session.scenario_subject_labels)
                        else None
                    )
                    formatted_story = format_readable_scenario_text(
                        sc.get("text", ""),
                        bold_characters=True,
                        numbered_beats=True,
                        subject_labels=subj_labels,
                    )
                    sc_points = round(err_cnt * cfg.points_per_scenario_error, 2)
                    part2_desc = (
                        f"### 📖 DIỄN BIẾN TÌNH HUỐNG {idx}/{total_scenarios}\n\n"
                        f"{formatted_story}"
                    )
                    part2_fields: list[tuple[str, str, bool]] = [
                        (
                            "🎯 Gợi ý lỗi vi phạm",
                            f"Có **`{err_cnt}` lỗi vi phạm** luật SA-MP\n*(Mỗi lỗi đúng **`+{cfg.points_per_scenario_error:g}đ`**)*",
                            True,
                        ),
                        (
                            "⏱️ Thời gian câu này",
                            f"**{sc_seconds} giây** (`{err_cnt} × {SECONDS_PER_SCENARIO_ERROR}s`)\nHết giờ <t:{end_unix}:R>",
                            True,
                        ),
                    ]
                    if subj_labels and cfg.practice_difficulty in PRACTICE_DIFFICULTY_SPECS:
                        diff_info = PRACTICE_DIFFICULTY_SPECS[cfg.practice_difficulty]
                        part2_fields.append(
                            (
                                "👥 Chủ thể & Mức độ",
                                f"**{len(subj_labels)} chủ thể** (`{', '.join(subj_labels)}`)\nMức độ: **{diff_info['label']}**",
                                True,
                            )
                        )
                    part2_fields.append(
                        (
                            "📝 Cách trả lời",
                            "Ghi rõ **chủ thể + mã luật** vi phạm tương ứng",
                            False,
                        )
                    )
                    step_view_p2 = ExamStepView(self, session, label="✅ DONE sớm")
                    msg_p2 = await self._send_exam_embeds(
                        thread,
                        title=f"PHẦN 2 — TÌNH HUỐNG {idx}/{total_scenarios} ({sc_points:g} ĐIỂM)",
                        description=part2_desc,
                        color=discord.Color.from_rgb(26, 188, 156),
                        fields=part2_fields,
                        footer="Đọc kỹ từng diễn biến [1], [2], [3]... • Bấm DONE sớm khi đã trả lời đủ",
                        view=step_view_p2,
                    )

                    await self._wait_for_stage(thread, session, sc_seconds)
                    session.accepting_answers = False
                    session.current_scenario_index = None
                    step_view_p2.disable_all()
                    try:
                        await msg_p2.edit(view=step_view_p2)
                    except discord.HTTPException:
                        pass
                    if session.cancelled:
                        await self._handle_cancelled(thread, session)
                        return
                    captured = len(session.stage_answers["scenarios"]) - before_count
                    await thread.send(
                        embed=discord.Embed(
                            title=f"ĐÃ CHỐT TÌNH HUỐNG {idx}/{total_scenarios}",
                            description=f"Đã ghi nhận **`{captured}`** tin nhắn bài làm Tình huống {idx}.",
                            color=discord.Color.green(),
                        )
                    )

            # ================= OPTIONAL RESERVE PROMPT FOR M.D =================
            has_staff_part = (
                (cfg.staff_command_count > 0 and gen.staff_commands)
                or (bool(cfg.staff_cases) and bool(gen.staff_cases))
            )
            if has_staff_part and cfg.staff_is_optional_reserve:
                choice_view = MdReserveChoiceView(session)
                choice_embed = discord.Embed(
                    title="PHẦN 3 DỰ PHÒNG (M.D — +5 ĐIỂM CẠNH TRANH)",
                    description=(
                        "Bạn đã hoàn thành 2 phần chính (thang **10 điểm**).\n"
                        "Bạn có muốn làm thêm **Phần 3 Dự phòng** (1 câu lệnh + 1 tình huống STAFF 4 ý) không?"
                    ),
                    color=discord.Color.gold(),
                )
                choice_msg = await thread.send(embed=choice_embed, view=choice_view)
                await choice_view.wait()
                choice_view.disable_all()
                try:
                    await choice_msg.edit(view=choice_view)
                except discord.HTTPException:
                    pass
                if session.cancelled:
                    await self._handle_cancelled(thread, session)
                    return

            # ================= PART 3: STAFF OPERATIONS =================
            if has_staff_part and session.include_reserve_staff:
                session.current_stage = "staff"
                session.accepting_answers = True
                end_unix = int(time.time()) + cfg.staff_seconds

                p3_lines: list[str] = []
                if gen.staff_commands:
                    p3_lines.append("### ⌨️ A. CÂU HỎI LỆNH / KIẾN THỨC GAME\n")
                    for idx, cmd in enumerate(gen.staff_commands[: cfg.staff_command_count], start=1):
                        p3_lines.append(
                            f"> **Câu {idx}** *(`{cfg.points_per_staff_command:g}đ`)*: {cmd.get('question', '').strip()}\n"
                        )

                if gen.staff_cases:
                    p3_lines.append("### 🎭 B. TÌNH HUỐNG NGHIỆP VỤ STAFF\n")
                    for c_idx, c_data in enumerate(gen.staff_cases[: len(cfg.staff_cases)], start=1):
                        spec = cfg.staff_cases[c_idx - 1]
                        formatted_case_story = format_readable_scenario_text(
                            c_data.get("story", ""),
                            bold_characters=False,
                            numbered_beats=True,
                        )
                        p3_lines.append(f"**{spec.title}:**\n\n{formatted_case_story}\n")
                        q_list = c_data.get("questions") or []
                        for q_idx, sub_spec in enumerate(spec.sub_questions):
                            q_text = (
                                q_list[q_idx].get("question", "").strip()
                                if q_idx < len(q_list) and isinstance(q_list[q_idx], dict)
                                else ""
                            )
                            p3_lines.append(
                                f"▸ **Ý {sub_spec.label})** *(`{sub_spec.points:g}đ`)* — {q_text}"
                            )
                        p3_lines.append("")

                part3_fields = [
                    ("⏱️ Thời gian", f"**{cfg.staff_seconds} giây**\nHết giờ <t:{end_unix}:R>", True),
                    (
                        "⚠️ Lưu ý quan trọng",
                        "Đọc kỹ các câu gài bẫy, nêu rõ trình tự xử lý thực tế",
                        True,
                    ),
                ]
                step_view_p3 = ExamStepView(self, session, label="✅ DONE sớm")
                msg_p3 = await self._send_exam_embeds(
                    thread,
                    title=f"PHẦN 3 — NGHIỆP VỤ STAFF ({cfg.max_staff_points:g} ĐIỂM)",
                    description="\n".join(p3_lines).strip(),
                    color=discord.Color.from_rgb(155, 89, 182),
                    fields=part3_fields,
                    footer="Trả lời rõ từng câu lệnh và từng ý a), b), c), d) • Bấm DONE sớm khi hoàn tất",
                    view=step_view_p3,
                )

                await self._wait_for_stage(thread, session, cfg.staff_seconds)
                session.accepting_answers = False
                step_view_p3.disable_all()
                try:
                    await msg_p3.edit(view=step_view_p3)
                except discord.HTTPException:
                    pass
                if session.cancelled:
                    await self._handle_cancelled(thread, session)
                    return

            # ================= DONE: GRADE & REPORT =================
            session.current_stage = "done"
            session.accepting_answers = False
            await thread.send(
                embed=discord.Embed(
                    title="HOÀN TẤT BÀI THI (DONE)",
                    description="Đã khóa bài làm. Bot đang quét lại và chấm điểm chi tiết...",
                    color=discord.Color.blurple(),
                )
            )

            try:
                score = await self._grade_exam(session)
            except Exception:
                logger.exception("Exam grading failed for session %s", session.session_id)
                await thread.send(
                    embed=discord.Embed(
                        title="LỖI CHẤM BÀI TỰ ĐỘNG",
                        description="Xin lỗi, gặp lỗi khi chấm bài lúc này. Bài làm của bạn vẫn được giữ nguyên trong phòng này để Quản lí xem trực tiếp.",
                        color=discord.Color.red(),
                    )
                )
                return

            await self._post_exam_result(thread, session, score)
            await self._log_exam_result(session, score)

            if isinstance(thread, discord.TextChannel):
                done_ts = int(time.time())
                delete_at = done_ts + FINISHED_ROOM_TTL_SECONDS
                member = thread.guild.get_member(session.user_id)
                if member is not None:
                    try:
                        await thread.set_permissions(
                            member,
                            view_channel=True,
                            send_messages=False,
                            read_message_history=True,
                        )
                    except discord.HTTPException:
                        pass
                base_topic = (getattr(thread, "topic", None) or f"Phòng thi {cfg.display_name} của {session.user_display} (ID: {session.user_id})").split("| DONE:")[0].strip()
                try:
                    await thread.edit(topic=f"{base_topic} | DONE:{done_ts}")
                except discord.HTTPException:
                    pass
                close_view = CloseExamChannelView(self.bot, session.user_id)
                await thread.send(
                    embed=discord.Embed(
                        title="ĐÓNG PHÒNG THI",
                        description=(
                            "Bạn có thể đọc lại bảng điểm và nhận xét bên trên.\n"
                            f"Phòng thi này sẽ **tự động xóa sau 1 tiếng** (<t:{delete_at}:R>), "
                            "hoặc bấm nút bên dưới để đóng & xóa ngay."
                        ),
                        color=discord.Color.light_grey(),
                    ),
                    view=close_view,
                )
                asyncio.create_task(self._schedule_auto_delete(thread))
            else:
                try:
                    await thread.edit(locked=True)
                except discord.HTTPException:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unhandled error in exam flow %s", session.session_id)
            try:
                close_view = (
                    CloseExamChannelView(self.bot, session.user_id)
                    if isinstance(thread, discord.TextChannel)
                    else None
                )
                err_embed = discord.Embed(
                    title="SỰ CỐ PHÒNG THI",
                    description="Phòng thi gặp sự cố ngoài ý muốn và đã dừng lại.",
                    color=discord.Color.red(),
                )
                if close_view is not None:
                    await thread.send(embed=err_embed, view=close_view)
                else:
                    await thread.send(embed=err_embed)
            except discord.HTTPException:
                pass
        finally:
            if gen_task is not None and not gen_task.done():
                gen_task.cancel()
            self._cleanup_session(session)

    async def _handle_cancelled(
        self, thread: discord.TextChannel | discord.Thread, session: ExamSession
    ) -> None:
        session.accepting_answers = False
        session.current_stage = "done"
        try:
            if isinstance(thread, discord.TextChannel):
                await thread.send(
                    embed=discord.Embed(
                        title="ĐÃ HỦY BÀI THI",
                        description="Bài thi đã được hủy. Phòng chat riêng này sẽ tự động xóa sau **5 giây**...",
                        color=discord.Color.red(),
                    )
                )
                await asyncio.sleep(5)
                await thread.delete(reason=f"Hủy bài thi thử {session.session_id}")
            else:
                await thread.send(
                    embed=discord.Embed(
                        title="ĐÃ HỦY BÀI THI",
                        description="Bài thi đã được hủy. Phòng thi sẽ bị khóa lại.",
                        color=discord.Color.red(),
                    )
                )
                await thread.edit(locked=True, archived=True)
        except discord.HTTPException:
            pass

    async def _post_exam_result(
        self,
        thread: discord.TextChannel | discord.Thread,
        session: ExamSession,
        score: ComputedExamScore,
    ) -> None:
        cfg = session.config
        ratio = score.total_score / score.total_max if score.total_max > 0 else 0.0
        color = (
            discord.Color.green()
            if ratio >= 0.8
            else discord.Color.gold()
            if ratio >= 0.5
            else discord.Color.red()
        )
        summary_embed = discord.Embed(
            title=f"KẾT QUẢ {cfg.display_name.upper()}",
            description=(
                f"**Thí sinh:** <@{session.user_id}> (`{session.user_display}`)\n"
                f"**Tổng điểm:** **`{score.total_score:g} / {score.total_max:g}`** ({round(ratio * 100)}%)"
            ),
            color=color,
            timestamp=datetime.now(timezone.utc),
        )
        if score.rule_max > 0:
            summary_embed.add_field(
                name="Phần 1: Luật SA-MP",
                value=f"**`{score.rule_score:g} / {score.rule_max:g}`**",
                inline=True,
            )
        if score.scenario_max > 0:
            summary_embed.add_field(
                name="Phần 2: Tình huống SA-MP",
                value=f"**`{score.scenario_score:g} / {score.scenario_max:g}`**",
                inline=True,
            )
        if score.staff_max > 0:
            summary_embed.add_field(
                name="Phần 3: Nghiệp vụ STAFF",
                value=f"**`{score.staff_score:g} / {score.staff_max:g}`**",
                inline=True,
            )
        if score.overall_comment:
            summary_embed.add_field(
                name="Nhận xét tổng quát",
                value=score.overall_comment,
                inline=False,
            )
        await thread.send(embed=summary_embed)

        # Detailed breakdown inside unified Embed card(s)
        detail_lines: list[str] = []
        if score.rule_details:
            detail_lines.append("**Phần 1 — Luật SA-MP:**")
            for item in score.rule_details:
                tag = "✅" if item["points"] >= 0.25 else ("⚠️" if item["points"] > 0 else "❌")
                note = f" — {item['note']}" if item["note"] else ""
                detail_lines.append(
                    f"{tag} `{item['code']}` ({item['english']}): **`+{item['points']:g}đ`**{note}"
                )
        if score.scenario_details:
            detail_lines.append("\n**Phần 2 — Tình huống SA-MP:**")
            for sc in score.scenario_details:
                matched_str = ", ".join(sc["matched"]) if sc["matched"] else "Không có"
                missing_str = ", ".join(sc["missing"]) if sc["missing"] else "Không thiếu"
                note = f" — {sc['note']}" if sc["note"] else ""
                detail_lines.append(
                    f"• **TH {sc['index']}** (**`{sc['points']:g}/{sc['max_points']:g}đ`**): "
                    f"Đúng `{matched_str}` · Thiếu `{missing_str}`{note}"
                )
        if score.staff_details:
            detail_lines.append("\n**Phần 3 — Nghiệp vụ STAFF:**")
            for st in score.staff_details:
                note = f" — {st['note']}" if st["note"] else ""
                detail_lines.append(
                    f"• **{st['label']}** (**`{st['points']:g}/{st['max_points']:g}đ`**){note}"
                )

        if detail_lines:
            await self._send_exam_embeds(
                thread,
                title="CHI TIẾT CHẤM ĐIỂM",
                description="\n".join(detail_lines).strip(),
                color=color,
            )

    async def _log_exam_result(
        self,
        session: ExamSession,
        score: ComputedExamScore,
    ) -> None:
        """Send a concise 1-block exam result log into #log-ai (0 bytes on Cloud Gist)."""
        log_channel_id = self.bot.config.event_log_channel_id
        if log_channel_id is None:
            return
        channel = self.bot.get_channel(log_channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(log_channel_id)
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                return
        if not hasattr(channel, "send"):
            return

        parts_summary: list[str] = []
        if score.rule_max > 0:
            parts_summary.append(f"Luật `{score.rule_score:g}/{score.rule_max:g}`")
        if score.scenario_max > 0:
            parts_summary.append(f"TH `{score.scenario_score:g}/{score.scenario_max:g}`")
        if score.staff_max > 0:
            parts_summary.append(f"STAFF `{score.staff_score:g}/{score.staff_max:g}`")

        now_str = datetime.now(VN_TZ).strftime("%d/%m/%Y %H:%M")
        mode_label = session.config.display_name
        if session.config.mode_key == "md" and session.include_reserve_staff:
            mode_label += " (+Dự phòng)"
        elif session.config.mode_key == "practice":
            mode_label += (
                f" ({session.config.num_rules} luật · {len(session.config.scenario_error_counts)} TH)"
            )

        log_text = (
            f"📝 **KẾT QUẢ THI THỬ** · `{now_str}`\n"
            f"> **ID / Tên:** `{session.user_id}` · <@{session.user_id}> (`{session.user_display}`)\n"
            f"> **Chế độ:** `{mode_label}`\n"
            f"> **Điểm:** **`{score.total_score:g} / {score.total_max:g}`** ({' · '.join(parts_summary)})"
        )
        try:
            await channel.send(log_text)
        except discord.HTTPException:
            logger.warning("Failed to send exam result log to channel %s", log_channel_id)


# ==================== DISCORD VIEWS & MODALS ====================


class ExamIngameNameModal(discord.ui.Modal, title="Nhập tên Ingame (bắt buộc có dấu _)"):
    """Modal shown on /thithu when the user has not yet bound a valid Ingame_Name."""

    ingame_input = discord.ui.TextInput(
        label="Tên Ingame của bạn (có dấu gạch dưới _)",
        placeholder="VD: Tran_Nguyen_Khoi",
        required=True,
        min_length=3,
        max_length=40,
    )

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        super().__init__()
        self.bot = bot

    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw = (self.ingame_input.value or "").strip()
        if not is_valid_ingame_name(raw):
            await interaction.response.send_message(
                "Tên Ingame không hợp lệ! Bắt buộc phải có dấu gạch dưới `_` và không chứa khoảng trắng "
                "(VD: `Tran_Nguyen_Khoi`). Hãy gõ lại `/thithu` để nhập lại.",
                ephemeral=True,
            )
            return

        canonical = await self.bot.event_store.set_user_character_name(
            interaction.user.id, normalize_character_name(raw)
        )
        view = ExamPanelView(self.bot)
        await interaction.response.send_message(
            content=f"Đã lưu tên Ingame **`{canonical}`** gắn với tài khoản Discord của bạn.\n\n"
            + format_exam_panel_text(ingame_name=canonical),
            view=view,
            ephemeral=True,
        )


class ExamPanelView(discord.ui.View):
    """Persistent 4-button panel matching the 1-2-3-4 text menu."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        super().__init__(timeout=None)
        self.bot = bot

    @discord.ui.button(
        label="1. Bài thi SUPPORT",
        style=discord.ButtonStyle.primary,
        custom_id="exam_panel:support",
    )
    async def btn_support(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self.bot.exam_manager.start_exam(interaction, build_support_exam_config())

    @discord.ui.button(
        label="2. Bài thi Manager Department",
        style=discord.ButtonStyle.danger,
        custom_id="exam_panel:md",
    )
    async def btn_md(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self.bot.exam_manager.start_exam(interaction, build_md_exam_config())

    @discord.ui.button(
        label="3. Bài thi Advisors",
        style=discord.ButtonStyle.primary,
        custom_id="exam_panel:advisors",
    )
    async def btn_advisors(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self.bot.exam_manager.start_exam(interaction, build_advisors_exam_config())

    @discord.ui.button(
        label="4. Luyện tập",
        style=discord.ButtonStyle.success,
        custom_id="exam_panel:practice",
    )
    async def btn_practice(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        view = PracticeChooserView(self.bot)
        await interaction.response.send_message(
            view.render_summary_text(),
            view=view,
            ephemeral=True,
        )


class CloseExamChannelView(discord.ui.View):
    """Persistent button shown after grading to let candidate or manager delete the ticket room."""

    def __init__(self, bot: "DiscordGeminiBot", owner_user_id: int | None = None) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.owner_user_id = owner_user_id

    @discord.ui.button(
        label="Đóng & Xóa phòng thi",
        style=discord.ButtonStyle.secondary,
        custom_id="exam_ticket:close",
    )
    async def close_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        channel = interaction.channel
        resolved_owner = (
            self.owner_user_id
            if self.owner_user_id is not None
            else extract_room_owner_id(channel)
        )
        if interaction.user.id != resolved_owner and not self.bot.is_api_manager(
            interaction.user
        ):
            await interaction.response.send_message(
                "Chỉ thí sinh hoặc Quản lí mới có quyền đóng phòng thi này.",
                ephemeral=True,
            )
            return
        await interaction.response.send_message("Đang đóng phòng thi...", ephemeral=True)
        if isinstance(channel, discord.TextChannel):
            try:
                await channel.delete(reason=f"Đóng phòng thi bởi {interaction.user}")
            except discord.HTTPException:
                pass


class PracticeCustomModal(discord.ui.Modal, title="Tùy chỉnh bài Luyện tập SA-MP"):
    """Modal letting the user freely pick rules, scenarios, errors, difficulty, and subjects (2..6)."""

    def __init__(
        self,
        bot: "DiscordGeminiBot",
        *,
        default_difficulty: str = "medium",
        default_subjects: int = 3,
    ) -> None:
        super().__init__()
        self.bot = bot
        diff_label = PRACTICE_DIFFICULTY_SPECS.get(default_difficulty, PRACTICE_DIFFICULTY_SPECS["medium"])["label"]

        self.rules_input = discord.ui.TextInput(
            label=f"Số câu Luật SA-MP (0 - {MAX_PRACTICE_RULES})",
            placeholder="VD: 5 (nhập 0 nếu chỉ muốn làm tình huống)",
            default="5",
            required=True,
            max_length=2,
        )
        self.scenarios_input = discord.ui.TextInput(
            label=f"Số câu Tình huống (0 - {MAX_PRACTICE_SCENARIOS})",
            placeholder="VD: 1 (nhập 0 nếu chỉ muốn ôn luật)",
            default="1",
            required=True,
            max_length=1,
        )
        self.errors_input = discord.ui.TextInput(
            label=f"Số lỗi vi phạm mỗi tình huống (1 - {MAX_PRACTICE_ERRORS_PER_SCENARIO})",
            placeholder="VD: 4 (bỏ qua nếu Số tình huống = 0)",
            default="4",
            required=True,
            max_length=2,
        )
        self.difficulty_input = discord.ui.TextInput(
            label="Mức độ (Dễ / Trung bình / Khó)",
            placeholder="Dễ (2 chủ thể) | Trung bình (3-6) | Khó (5-6)",
            default=str(diff_label),
            required=True,
            max_length=15,
        )
        self.subjects_input = discord.ui.TextInput(
            label=f"Số lượng chủ thể ({MIN_PRACTICE_SUBJECTS} - {MAX_PRACTICE_SUBJECTS})",
            placeholder="Dễ: 2 | Trung bình: 3-6 | Khó: 5-6",
            default=str(default_subjects),
            required=True,
            max_length=1,
        )
        self.add_item(self.rules_input)
        self.add_item(self.scenarios_input)
        self.add_item(self.errors_input)
        self.add_item(self.difficulty_input)
        self.add_item(self.subjects_input)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        try:
            num_rules = int(self.rules_input.value.strip())
            num_scenarios = int(self.scenarios_input.value.strip())
            errors_per = int(self.errors_input.value.strip()) if num_scenarios > 0 else 1
            norm_diff = normalize_practice_difficulty(self.difficulty_input.value)
            subjects = int(self.subjects_input.value.strip()) if num_scenarios > 0 else None
            cfg = build_practice_exam_config(
                num_rules,
                num_scenarios,
                errors_per,
                difficulty=norm_diff,
                subject_count=subjects,
            )
        except ValueError as exc:
            await interaction.response.send_message(f"Thông số chưa hợp lệ: {exc}", ephemeral=True)
            return

        await self.bot.exam_manager.start_exam(interaction, cfg)


class PracticeDifficultySelect(discord.ui.Select):
    """Dropdown selecting practice difficulty (Dễ / Trung bình / Khó)."""

    def __init__(self, selected: str = "medium") -> None:
        options = [
            discord.SelectOption(
                label="Mức độ: Dễ",
                value="easy",
                description="Mặc định 2 chủ thể · Không trộn lẫn, dễ nhận biết",
                emoji="🟢",
                default=(selected == "easy"),
            ),
            discord.SelectOption(
                label="Mức độ: Trung bình",
                value="medium",
                description="3–6 chủ thể · Có yếu tố trộn lẫn nhẹ giữa các chủ thể",
                emoji="🟡",
                default=(selected == "medium"),
            ),
            discord.SelectOption(
                label="Mức độ: Khó",
                value="hard",
                description="5–6 chủ thể · Trộn lẫn nhiều tương tác phức tạp",
                emoji="🔴",
                default=(selected == "hard"),
            ),
        ]
        super().__init__(
            placeholder="Chọn mức độ tình huống (Dễ / Trung bình / Khó)...",
            min_values=1,
            max_values=1,
            options=options,
            row=0,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if isinstance(view, PracticeChooserView):
            view.set_difficulty(self.values[0])
            await interaction.response.edit_message(content=view.render_summary_text(), view=view)


class PracticeSubjectSelect(discord.ui.Select):
    """Dropdown selecting number of subjects allowed for the active difficulty."""

    def __init__(self, difficulty: str = "medium", selected: int = 3) -> None:
        super().__init__(
            placeholder="Chọn số lượng chủ thể (2 - 6)...",
            min_values=1,
            max_values=1,
            options=self._build_options(difficulty, selected),
            row=1,
        )

    @staticmethod
    def _build_options(difficulty: str, selected: int) -> list[discord.SelectOption]:
        spec = PRACTICE_DIFFICULTY_SPECS.get(difficulty, PRACTICE_DIFFICULTY_SPECS["medium"])
        min_s = int(spec["min_subjects"])
        max_s = int(spec["max_subjects"])
        sample_hint = {
            2: "VD: A, B hoặc M, N",
            3: "VD: A, B, C hoặc M, N, O",
            4: "VD: A, B, C, D hoặc M, N, O, P",
            5: "VD: A, B, C, D, E hoặc M, N, O, P, Q",
            6: "VD: A, B, C, D, E, F hoặc M, N, O, P, Q, R",
        }
        opts: list[discord.SelectOption] = []
        for n in range(min_s, max_s + 1):
            label = f"{n} chủ thể" + (" (Mặc định cho Dễ)" if difficulty == "easy" else "")
            opts.append(
                discord.SelectOption(
                    label=label,
                    value=str(n),
                    description=sample_hint.get(n, f"{n} chủ thể xếp theo chữ cái liên tiếp"),
                    emoji="👥",
                    default=(n == selected),
                )
            )
        return opts

    def sync_options(self, difficulty: str, selected: int) -> None:
        self.options = self._build_options(difficulty, selected)

    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if isinstance(view, PracticeChooserView):
            view.set_subject_count(int(self.values[0]))
            await interaction.response.edit_message(content=view.render_summary_text(), view=view)


class PracticeChooserView(discord.ui.View):
    """Ephemeral chooser shown when clicking '4. Luyện tập' with Difficulty + Subject selectors."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        super().__init__(timeout=180)
        self.bot = bot
        self.selected_difficulty: str = "medium"
        self.selected_subjects: int = int(PRACTICE_DIFFICULTY_SPECS["medium"]["default_subjects"])
        self.difficulty_select = PracticeDifficultySelect(self.selected_difficulty)
        self.subject_select = PracticeSubjectSelect(self.selected_difficulty, self.selected_subjects)
        self.add_item(self.difficulty_select)
        self.add_item(self.subject_select)

    def set_difficulty(self, difficulty: str) -> None:
        norm = normalize_practice_difficulty(difficulty)
        self.selected_difficulty = norm
        spec = PRACTICE_DIFFICULTY_SPECS[norm]
        min_s = int(spec["min_subjects"])
        max_s = int(spec["max_subjects"])
        if not (min_s <= self.selected_subjects <= max_s):
            self.selected_subjects = int(spec["default_subjects"])
        for opt in self.difficulty_select.options:
            opt.default = opt.value == norm
        self.subject_select.sync_options(norm, self.selected_subjects)

    def set_subject_count(self, count: int) -> None:
        spec = PRACTICE_DIFFICULTY_SPECS[self.selected_difficulty]
        min_s = int(spec["min_subjects"])
        max_s = int(spec["max_subjects"])
        self.selected_subjects = max(min_s, min(max_s, int(count)))
        self.subject_select.sync_options(self.selected_difficulty, self.selected_subjects)

    def render_summary_text(self) -> str:
        spec = PRACTICE_DIFFICULTY_SPECS[self.selected_difficulty]
        return (
            "**CHẾ ĐỘ LUYỆN TẬP LUẬT SA-MP**\n"
            f"• **Mức độ đang chọn:** **{spec['label']}** *({spec['short_desc']})*\n"
            f"• **Số lượng chủ thể:** **`{self.selected_subjects}` chủ thể** *(xếp theo dãy chữ cái liên tiếp VD: A–F, M–R...)*\n\n"
            "Chọn **Mức độ** & **Số chủ thể** ở 2 menu bên dưới, sau đó bấm chế độ luyện tập bạn muốn:\n"
            f"-# Tùy chỉnh tối đa **{MAX_PRACTICE_RULES} luật SA-MP**, **{MAX_PRACTICE_SCENARIOS} tình huống**, **{MAX_PRACTICE_ERRORS_PER_SCENARIO} lỗi/tình huống** và **{MAX_PRACTICE_SUBJECTS} chủ thể**."
        )

    @discord.ui.button(
        label="Ôn nhanh (5 luật + 1 TH / 4 lỗi)",
        style=discord.ButtonStyle.primary,
        row=2,
    )
    async def preset_quick(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self.bot.exam_manager.start_exam(
            interaction,
            build_practice_exam_config(
                5,
                1,
                4,
                difficulty=self.selected_difficulty,
                subject_count=self.selected_subjects,
            ),
        )

    @discord.ui.button(
        label="Ôn chuẩn (10 luật + 2 TH / 5 lỗi)",
        style=discord.ButtonStyle.primary,
        row=2,
    )
    async def preset_standard(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self.bot.exam_manager.start_exam(
            interaction,
            build_practice_exam_config(
                10,
                2,
                5,
                difficulty=self.selected_difficulty,
                subject_count=self.selected_subjects,
            ),
        )

    @discord.ui.button(
        label="Chỉ ôn Luật (10 câu)",
        style=discord.ButtonStyle.secondary,
        row=3,
    )
    async def preset_rules_only(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self.bot.exam_manager.start_exam(
            interaction, build_practice_exam_config(10, 0, 1)
        )

    @discord.ui.button(
        label="Tùy chỉnh số câu (Max 37 luật / 3 TH)",
        style=discord.ButtonStyle.success,
        row=3,
    )
    async def custom_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await interaction.response.send_modal(
            PracticeCustomModal(
                self.bot,
                default_difficulty=self.selected_difficulty,
                default_subjects=self.selected_subjects,
            )
        )


class ExamStepView(discord.ui.View):
    """Controls under each exam part: submit early or cancel exam."""

    def __init__(self, manager: ExamManager, session: ExamSession, *, label: str) -> None:
        super().__init__(timeout=None)
        self.manager = manager
        self.session = session
        self.submit_btn.label = label

    def disable_all(self) -> None:
        for item in self.children:
            if isinstance(item, discord.ui.Button):
                item.disabled = True

    @discord.ui.button(label="✅ DONE sớm", style=discord.ButtonStyle.success)
    async def submit_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        if interaction.user.id != self.session.user_id:
            await interaction.response.send_message(
                "Chỉ thí sinh của phòng thi này mới có thể thao tác.", ephemeral=True
            )
            return
        self.session.step_done_event.set()
        await interaction.response.send_message("Đã xác nhận DONE sớm, chuyển bước tiếp theo!", ephemeral=True)

    @discord.ui.button(label="Hủy bài thi", style=discord.ButtonStyle.danger)
    async def cancel_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        if interaction.user.id != self.session.user_id and not self.manager.bot.is_api_manager(
            interaction.user
        ):
            await interaction.response.send_message(
                "Chỉ thí sinh hoặc Quản lí mới có thể hủy bài thi này.", ephemeral=True
            )
            return
        self.session.cancelled = True
        self.session.step_done_event.set()
        await interaction.response.send_message("Đang hủy phòng thi...", ephemeral=True)


class MdReserveChoiceView(discord.ui.View):
    """Optional Part 3 (Reserve +5 pts) choice shown after M.D finishes Parts 1 & 2."""

    def __init__(self, session: ExamSession) -> None:
        super().__init__(timeout=60)
        self.session = session

    def disable_all(self) -> None:
        for item in self.children:
            if isinstance(item, discord.ui.Button):
                item.disabled = True

    @discord.ui.button(label="Làm thêm Phần 3 Dự phòng (+5đ)", style=discord.ButtonStyle.primary)
    async def take_reserve(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        if interaction.user.id != self.session.user_id:
            await interaction.response.send_message(
                "Chỉ thí sinh của phòng thi này mới có thể chọn.", ephemeral=True
            )
            return
        self.session.include_reserve_staff = True
        await interaction.response.send_message("Bắt đầu Phần 3 Dự phòng!", ephemeral=True)
        self.stop()

    @discord.ui.button(label="Chấm điểm ngay (Thang 10đ)", style=discord.ButtonStyle.success)
    async def grade_now(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        if interaction.user.id != self.session.user_id:
            await interaction.response.send_message(
                "Chỉ thí sinh của phòng thi này mới có thể chọn.", ephemeral=True
            )
            return
        self.session.include_reserve_staff = False
        await interaction.response.send_message("Đang chuyển sang chấm điểm thang 10!", ephemeral=True)
        self.stop()
