"""Private Ticket Room system (`/tickets`) for voice interviews, exams, and private complaints."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import discord

from src.exam_manager import (
    _is_management_role,
    resolve_exam_category,
    slugify_channel_part,
)

if TYPE_CHECKING:
    from src.bot import DiscordGeminiBot


logger = logging.getLogger(__name__)

TICKET_TOPIC_PREFIX = "TICKET |"
VOICE_INTERVIEW_PREFIX = "Phỏng vấn "
TICKET_CREATE_COOLDOWN_SECONDS = 5 * 60  # 5 minutes per user between room creations
TICKET_IDLE_DELETE_SECONDS = 15 * 60  # 15 minutes auto-delete if empty / nobody joins
TICKET_SWEEP_INTERVAL_SECONDS = 60  # Background idle-room check every 1 minute

_TICKET_OWNER_RE = re.compile(r"\(ID:\s*(\d+)\)")
_TICKET_CREATED_RE = re.compile(r"\|\s*CREATED:(\d+)")


@dataclass(frozen=True)
class TicketTypeSpec:
    """Definition of a ticket room type in the `/tickets` menu."""

    key: str
    number: int
    display_name: str
    slug: str
    button_label: str
    required_role: str
    required_role_label: str
    description: str
    channel_kind: str = "text"  # "text" | "voice"


@dataclass
class VoiceTicketMeta:
    """Runtime metadata for a created voice interview ticket channel."""

    owner_id: int
    created_at: int
    had_member_join: bool = False


TICKET_TYPES: dict[str, TicketTypeSpec] = {
    "phong_van": TicketTypeSpec(
        key="phong_van",
        number=1,
        display_name="Mic phỏng vấn",
        slug="phong-van",
        button_label="1. Tạo mic phỏng vấn",
        required_role="phổ biến - staff",
        required_role_label="Phổ biến - STAFF",
        description="Kênh thoại phỏng vấn riêng giữa người tạo và Quản lí / Manager Department.",
        channel_kind="voice",
    ),
    "thi": TicketTypeSpec(
        key="thi",
        number=2,
        display_name="Phòng thi",
        slug="phong-thi",
        button_label="2. Tạo phòng thi",
        required_role="helper",
        required_role_label="Helper",
        description="Phòng thi riêng giữa người tạo và Quản lí / Manager Department.",
        channel_kind="text",
    ),
    "khieu_nai": TicketTypeSpec(
        key="khieu_nai",
        number=3,
        display_name="Phòng khiếu nại riêng",
        slug="khieu-nai-rieng",
        button_label="3. Tạo phòng khiếu nại riêng",
        required_role="member",
        required_role_label="Member",
        description="Phòng tiếp nhận và xử lý khiếu nại riêng tư cùng Quản lí / Manager Department.",
        channel_kind="text",
    ),
}


def format_ticket_menu_text() -> str:
    """Render the exact `/tickets` menu prompt."""
    return (
        "**MENU TẠO PHÒNG**\n"
        "1. Tạo mic phỏng vấn.\n"
        "2. Tạo phòng thi.\n"
        "3. Tạo phòng khiếu nại riêng."
    )


def format_ticket_channel_name(
    creator_name: str,
    type_key: str,
    *,
    fallback_id: int = 0,
) -> str:
    """Format private ticket channel name (voice interview or text room)."""
    spec = TICKET_TYPES.get(type_key)
    if spec is not None and spec.channel_kind == "voice":
        cleaned_creator = re.sub(r"\s+", " ", (creator_name or "").strip())
        if not cleaned_creator:
            cleaned_creator = str(fallback_id or "user")
        return f"{VOICE_INTERVIEW_PREFIX}{cleaned_creator}"[:100]

    func_slug = spec.slug if spec is not None else slugify_channel_part(type_key, fallback="phong")
    creator_slug = slugify_channel_part(
        creator_name, fallback=str(fallback_id or "user"), max_len=45
    )
    return f"{creator_slug}-{func_slug}"[:90]


def build_ticket_channel_topic(
    spec: TicketTypeSpec,
    creator_label: str,
    user_id: int,
    created_unix: int,
) -> str:
    """Build structured channel topic used for ownership & restart-safe 15-min idle cleanup."""
    return (
        f"{TICKET_TOPIC_PREFIX} {spec.display_name} | "
        f"Chủ phòng: {creator_label} (ID: {user_id}) | CREATED:{created_unix}"
    )


def _strip_accents_lower(text: str) -> str:
    replaced = (text or "").replace("đ", "d").replace("Đ", "d")
    normalized = unicodedata.normalize("NFKD", replaced)
    no_marks = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_marks).strip().lower()


def is_voice_ticket_channel(
    channel: Any,
    *,
    allowed_category_ids: tuple[int | None, ...] = (),
    allowed_category_names: tuple[str, ...] = ("Khu Vực Phỏng Vấn", "PHÒNG MÔ PHỔNG"),
    exam_category_id: int | None = None,
    exam_category_name: str = "PHÒNG MÔ PHỔNG",
    tracked_ids: set[int] | None = None,
) -> bool:
    """Return True if ``channel`` is a voice interview mic created via `/tickets`."""
    if channel is None:
        return False
    ch_id = getattr(channel, "id", None)
    if tracked_ids and ch_id in tracked_ids:
        return True
    is_voice = isinstance(channel, discord.VoiceChannel) or getattr(channel, "type", None) == discord.ChannelType.voice
    if not is_voice:
        return False
    name = (getattr(channel, "name", None) or "").strip()
    if not name.lower().startswith(VOICE_INTERVIEW_PREFIX.strip().lower()):
        return False
    cat = getattr(channel, "category", None)
    cat_id = getattr(channel, "category_id", None) or getattr(cat, "id", None)
    valid_ids = {cid for cid in (*allowed_category_ids, exam_category_id) if cid is not None}
    if valid_ids and cat_id in valid_ids:
        return True
    cat_name = _strip_accents_lower(unicodedata.normalize("NFKC", (getattr(cat, "name", "") or "")))
    if cat_name:
        for candidate in (*allowed_category_names, exam_category_name):
            cand_norm = _strip_accents_lower(unicodedata.normalize("NFKC", candidate or ""))
            if cand_norm and (cat_name == cand_norm or cand_norm in cat_name):
                return True
    return False


def is_ticket_channel(
    channel: Any,
    *,
    allowed_category_ids: tuple[int | None, ...] = (),
    allowed_category_names: tuple[str, ...] = ("Khu Vực Phỏng Vấn", "PHÒNG MÔ PHỔNG"),
    exam_category_id: int | None = None,
    exam_category_name: str = "PHÒNG MÔ PHỔNG",
    tracked_voice_ids: set[int] | None = None,
) -> bool:
    """Return True if ``channel`` is a text or voice ticket room created via `/tickets`."""
    if channel is None:
        return False
    topic = getattr(channel, "topic", None) or ""
    if topic.startswith(TICKET_TOPIC_PREFIX):
        return True
    return is_voice_ticket_channel(
        channel,
        allowed_category_ids=allowed_category_ids,
        allowed_category_names=allowed_category_names,
        exam_category_id=exam_category_id,
        exam_category_name=exam_category_name,
        tracked_ids=tracked_voice_ids,
    )


def extract_owner_id_from_text(text: str | None) -> int | None:
    """Extract Discord user ID from a `(ID: 12345)` marker in a topic or embed footer."""
    if not text:
        return None
    match = _TICKET_OWNER_RE.search(text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def extract_ticket_owner_id(channel: Any, *, message: Any = None) -> int | None:
    """Extract the creator's Discord user ID from a ticket channel topic or control embed footer."""
    topic = getattr(channel, "topic", None) or ""
    if topic.startswith(TICKET_TOPIC_PREFIX):
        owner = extract_owner_id_from_text(topic)
        if owner is not None:
            return owner
    if message is not None:
        for embed in getattr(message, "embeds", None) or ():
            footer = getattr(embed, "footer", None)
            footer_text = getattr(footer, "text", None) if footer is not None else None
            owner = extract_owner_id_from_text(footer_text)
            if owner is not None:
                return owner
    return None


def extract_ticket_created_timestamp(channel: Any) -> int | None:
    """Extract Unix creation timestamp from a text ticket room's topic."""
    topic = getattr(channel, "topic", None) or ""
    if not topic.startswith(TICKET_TOPIC_PREFIX):
        return None
    match = _TICKET_CREATED_RE.search(topic)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def has_required_ticket_role(user: Any, required_role: str) -> bool:
    """Strictly check whether ``user`` holds a Discord role matching ``required_role``."""
    req_nfkc = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", required_role or "")).strip().lower()
    req_ascii = _strip_accents_lower(req_nfkc)
    if not req_nfkc:
        return True
    roles = getattr(user, "roles", None) or ()
    for role in roles:
        raw_name = getattr(role, "name", "") or ""
        role_nfkc = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", raw_name)).strip().lower()
        role_ascii = _strip_accents_lower(role_nfkc)
        if req_nfkc in role_nfkc or (req_ascii and req_ascii in role_ascii):
            return True
    return False


def format_cooldown_remaining(seconds: int) -> str:
    """Format remaining cooldown seconds into readable Vietnamese duration."""
    secs = max(1, int(seconds))
    mins, rem = divmod(secs, 60)
    if mins > 0 and rem > 0:
        return f"{mins} phút {rem} giây"
    if mins > 0:
        return f"{mins} phút"
    return f"{rem} giây"


def build_private_ticket_overwrites(
    guild: discord.Guild,
    creator: discord.Member | discord.User,
) -> dict[discord.Role | discord.Member | discord.Object, discord.PermissionOverwrite]:
    """Restrict text room visibility strictly to creator, Manager Department, Quản lí, and bot."""
    overwrites: dict[discord.Role | discord.Member | discord.Object, discord.PermissionOverwrite] = {
        guild.default_role: discord.PermissionOverwrite(view_channel=False),
        creator: discord.PermissionOverwrite(
            view_channel=True,
            send_messages=True,
            read_message_history=True,
            attach_files=True,
            embed_links=True,
        ),
    }
    if guild.me is not None:
        overwrites[guild.me] = discord.PermissionOverwrite(
            view_channel=True,
            send_messages=True,
            read_message_history=True,
            manage_channels=True,
            manage_messages=True,
            attach_files=True,
            embed_links=True,
        )
    for role in getattr(guild, "roles", None) or ():
        if role.is_default():
            continue
        if _is_management_role(role):
            overwrites[role] = discord.PermissionOverwrite(
                view_channel=True,
                send_messages=True,
                read_message_history=True,
                manage_messages=True,
                attach_files=True,
                embed_links=True,
            )
    return overwrites


def build_private_voice_overwrites(
    guild: discord.Guild,
    creator: discord.Member | discord.User,
) -> dict[discord.Role | discord.Member | discord.Object, discord.PermissionOverwrite]:
    """Restrict voice interview mic strictly to creator, Manager Department, Quản lí, and bot."""
    overwrites: dict[discord.Role | discord.Member | discord.Object, discord.PermissionOverwrite] = {
        guild.default_role: discord.PermissionOverwrite(
            view_channel=False,
            connect=False,
        ),
        creator: discord.PermissionOverwrite(
            view_channel=True,
            connect=True,
            speak=True,
            stream=True,
            use_voice_activation=True,
            send_messages=True,
            read_message_history=True,
            attach_files=True,
            embed_links=True,
        ),
    }
    if guild.me is not None:
        overwrites[guild.me] = discord.PermissionOverwrite(
            view_channel=True,
            connect=True,
            speak=True,
            manage_channels=True,
            manage_messages=True,
            move_members=True,
            send_messages=True,
            read_message_history=True,
            attach_files=True,
            embed_links=True,
        )
    for role in getattr(guild, "roles", None) or ():
        if role.is_default():
            continue
        if _is_management_role(role):
            overwrites[role] = discord.PermissionOverwrite(
                view_channel=True,
                connect=True,
                speak=True,
                stream=True,
                use_voice_activation=True,
                mute_members=True,
                deafen_members=True,
                move_members=True,
                send_messages=True,
                read_message_history=True,
                manage_messages=True,
                attach_files=True,
                embed_links=True,
            )
    return overwrites


class TicketManager:
    """Manages `/tickets` private text & voice rooms, 5-min cooldown, and 15-min idle deletion."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        self.bot = bot
        self._last_created_at: dict[int, float] = {}
        self._starting_users: set[int] = set()
        self._channels_with_chat: set[int] = set()
        self._voice_tickets: dict[int, VoiceTicketMeta] = {}
        self._cleanup_task: asyncio.Task[Any] | None = None
        self._idle_tasks: dict[int, asyncio.Task[Any]] = {}

    def remaining_cooldown(self, user_id: int, *, now: float | None = None) -> int:
        """Return remaining seconds of the 5-minute creation cooldown for ``user_id``."""
        last_ts = self._last_created_at.get(user_id)
        if last_ts is None:
            return 0
        current = time.time() if now is None else now
        remaining = TICKET_CREATE_COOLDOWN_SECONDS - (current - last_ts)
        if remaining <= 0:
            self._last_created_at.pop(user_id, None)
            return 0
        return int(remaining + 0.999)

    def _is_known_voice_ticket(self, channel: Any) -> bool:
        return is_voice_ticket_channel(
            channel,
            allowed_category_ids=(
                self.bot.config.ticket_interview_category_id,
                self.bot.config.exam_category_id,
            ),
            allowed_category_names=(
                self.bot.config.ticket_interview_category_name,
                self.bot.config.exam_category_name,
            ),
            tracked_ids=set(self._voice_tickets.keys()),
        )

    def _category_target_for_type(self, type_key: str) -> tuple[int | None, str]:
        """Return ``(category_id, category_name)`` configured for each `/tickets` room type."""
        if type_key == "phong_van":
            return (
                self.bot.config.ticket_interview_category_id,
                self.bot.config.ticket_interview_category_name,
            )
        if type_key == "khieu_nai":
            return (
                self.bot.config.ticket_complaint_category_id,
                self.bot.config.ticket_complaint_category_name,
            )
        return (
            self.bot.config.exam_category_id,
            self.bot.config.exam_category_name,
        )

    def record_room_message(self, message: discord.Message) -> bool:
        """Track human chat activity inside text `/tickets` rooms so active rooms are not auto-deleted."""
        channel = getattr(message, "channel", None)
        topic = getattr(channel, "topic", None) or ""
        if not topic.startswith(TICKET_TOPIC_PREFIX):
            return False
        if not getattr(message.author, "bot", False):
            ch_id = getattr(channel, "id", None)
            if ch_id is not None:
                self._channels_with_chat.add(ch_id)
                task = self._idle_tasks.pop(ch_id, None)
                if task is not None and not task.done():
                    task.cancel()
        return True

    def record_voice_state(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> bool:
        """Track when any human joins a `/tickets` interview voice channel so it won't auto-delete."""
        if getattr(member, "bot", False):
            return False
        joined_ch = getattr(after, "channel", None)
        if joined_ch is None or not self._is_known_voice_ticket(joined_ch):
            return False
        ch_id = joined_ch.id
        meta = self._voice_tickets.get(ch_id)
        if meta is not None:
            meta.had_member_join = True
        else:
            created_dt = getattr(joined_ch, "created_at", None)
            created_ts = int(created_dt.timestamp()) if created_dt is not None else int(time.time())
            self._voice_tickets[ch_id] = VoiceTicketMeta(
                owner_id=0, created_at=created_ts, had_member_join=True
            )
        task = self._idle_tasks.pop(ch_id, None)
        if task is not None and not task.done():
            task.cancel()
        return True

    def get_room_owner_id(self, channel: Any, *, message: Any = None) -> int | None:
        """Resolve owner Discord ID for either text or voice ticket channels."""
        ch_id = getattr(channel, "id", None)
        if ch_id in self._voice_tickets and self._voice_tickets[ch_id].owner_id:
            return self._voice_tickets[ch_id].owner_id
        return extract_ticket_owner_id(channel, message=message)

    def start_cleanup_loop(self) -> None:
        """Start background sweeper that removes empty `/tickets` rooms & idle voice mics after 15m."""
        if self._cleanup_task is not None and not self._cleanup_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _sweeper() -> None:
            while True:
                try:
                    await self.sweep_idle_ticket_rooms()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("Ticket idle cleanup sweep failed", exc_info=True)
                await asyncio.sleep(TICKET_SWEEP_INTERVAL_SECONDS)

        self._cleanup_task = loop.create_task(_sweeper())

    async def _channel_has_human_chat(self, channel: discord.TextChannel) -> bool:
        """Return True if any non-bot user has sent a message in ``channel``."""
        if channel.id in self._channels_with_chat:
            return True
        if not hasattr(channel, "history"):
            return False
        try:
            async for msg in channel.history(limit=25):
                if not getattr(msg.author, "bot", False):
                    self._channels_with_chat.add(channel.id)
                    return True
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return True
        return False

    def _voice_channel_had_join(self, channel: discord.VoiceChannel) -> bool:
        """Return True if any non-bot user has ever joined (or is currently in) ``channel``."""
        meta = self._voice_tickets.get(channel.id)
        if meta is not None and meta.had_member_join:
            return True
        for member in getattr(channel, "members", None) or ():
            if not getattr(member, "bot", False):
                if meta is not None:
                    meta.had_member_join = True
                else:
                    created_dt = getattr(channel, "created_at", None)
                    created_ts = int(created_dt.timestamp()) if created_dt is not None else int(time.time())
                    self._voice_tickets[channel.id] = VoiceTicketMeta(
                        owner_id=0, created_at=created_ts, had_member_join=True
                    )
                return True
        return False

    def _voice_created_timestamp(self, channel: Any) -> int | None:
        meta = self._voice_tickets.get(getattr(channel, "id", -1))
        if meta is not None:
            return meta.created_at
        created_dt = getattr(channel, "created_at", None)
        if created_dt is not None:
            return int(created_dt.timestamp())
        return None

    async def sweep_idle_ticket_rooms(self, *, now_unix: int | None = None) -> int:
        """Delete idle `/tickets` text rooms (no chat >=15m) and voice mics (nobody joined >=15m)."""
        now_ts = int(time.time()) if now_unix is None else now_unix
        deleted = 0
        for guild in getattr(self.bot, "guilds", None) or ():
            # 1. Text ticket rooms
            for ch in list(getattr(guild, "text_channels", None) or ()):
                created_ts = extract_ticket_created_timestamp(ch)
                if created_ts is None:
                    continue
                if now_ts - created_ts < TICKET_IDLE_DELETE_SECONDS:
                    continue
                if await self._channel_has_human_chat(ch):
                    continue
                try:
                    await ch.delete(reason="Tự động xóa phòng ticket do không có tin nhắn sau 15 phút")
                    self._idle_tasks.pop(ch.id, None)
                    self._channels_with_chat.discard(ch.id)
                    deleted += 1
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    pass

            # 2. Voice interview mics
            for vc in list(getattr(guild, "voice_channels", None) or ()):
                if not self._is_known_voice_ticket(vc):
                    continue
                created_ts = self._voice_created_timestamp(vc)
                if created_ts is None:
                    continue
                if now_ts - created_ts < TICKET_IDLE_DELETE_SECONDS:
                    continue
                if self._voice_channel_had_join(vc):
                    continue
                try:
                    await vc.delete(reason="Tự động xóa mic phỏng vấn do không có ai vào kênh sau 15 phút")
                    self._idle_tasks.pop(vc.id, None)
                    self._voice_tickets.pop(vc.id, None)
                    deleted += 1
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    pass

        if deleted:
            logger.info("Auto-deleted %d idle /tickets room(s)/mic(s) after 15 minutes", deleted)
        return deleted

    async def _schedule_idle_check(
        self,
        channel: discord.TextChannel | discord.VoiceChannel,
        *,
        is_voice: bool = False,
        delay_seconds: int = TICKET_IDLE_DELETE_SECONDS,
    ) -> None:
        """Sleep ``delay_seconds`` and delete ``channel`` if still completely unused."""
        try:
            await asyncio.sleep(delay_seconds)
            if is_voice:
                if self._voice_channel_had_join(channel):  # type: ignore[arg-type]
                    return
                await channel.delete(reason="Tự động xóa mic phỏng vấn do không có ai vào kênh sau 15 phút")
                self._voice_tickets.pop(channel.id, None)
            else:
                if await self._channel_has_human_chat(channel):  # type: ignore[arg-type]
                    return
                await channel.delete(reason="Tự động xóa phòng ticket do không có tin nhắn sau 15 phút")
                self._channels_with_chat.discard(channel.id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException, asyncio.CancelledError):
            pass
        finally:
            self._idle_tasks.pop(channel.id, None)

    async def create_ticket_room(
        self,
        interaction: discord.Interaction,
        type_key: str,
    ) -> None:
        """Validate role & 5-minute cooldown, create private text/voice channel in PHÒNG MÔ PHỔNG."""
        spec = TICKET_TYPES.get(type_key)
        if spec is None:
            await interaction.response.send_message(
                "Loại phòng không hợp lệ.",
                ephemeral=True,
            )
            return

        if not has_required_ticket_role(interaction.user, spec.required_role):
            await interaction.response.send_message(
                f"Bạn không đủ quyền! Cần có Role **{spec.required_role_label}** để mở **{spec.display_name}**.",
                ephemeral=True,
            )
            return

        wait_secs = self.remaining_cooldown(interaction.user.id)
        if wait_secs > 0:
            await interaction.response.send_message(
                f"Bạn vừa tạo phòng gần đây! Vui lòng đợi **{format_cooldown_remaining(wait_secs)}** nữa mới có thể tạo phòng mới.",
                ephemeral=True,
            )
            return

        guild = interaction.guild
        channel = interaction.channel
        if guild is None:
            await interaction.response.send_message(
                "Chỉ có thể tạo phòng trong server.",
                ephemeral=True,
            )
            return

        if interaction.user.id in self._starting_users:
            await interaction.response.send_message(
                "Phòng của bạn đang được khởi tạo, vui lòng chờ vài giây...",
                ephemeral=True,
            )
            return

        self._starting_users.add(interaction.user.id)
        await interaction.response.defer(ephemeral=True, thinking=True)

        try:
            stored_char = self.bot.event_store.get_user_character_name(interaction.user.id)
            creator_label = (
                stored_char
                or getattr(interaction.user, "display_name", None)
                or getattr(interaction.user, "name", None)
                or str(interaction.user.id)
            )
            room_name = format_ticket_channel_name(
                creator_label, spec.key, fallback_id=interaction.user.id
            )
            target_cat_id, target_cat_name = self._category_target_for_type(spec.key)
            target_category = (
                resolve_exam_category(guild, target_cat_id, target_cat_name)
                or getattr(channel, "category", None)
            )
            created_unix = int(time.time())
            is_voice = spec.channel_kind == "voice"

            try:
                if is_voice:
                    overwrites = build_private_voice_overwrites(guild, interaction.user)
                    ticket_channel: Any = await guild.create_voice_channel(
                        name=room_name,
                        category=target_category,
                        overwrites=overwrites,
                        reason=f"Tạo {spec.display_name} cho {creator_label}",
                    )
                    self._voice_tickets[ticket_channel.id] = VoiceTicketMeta(
                        owner_id=interaction.user.id,
                        created_at=created_unix,
                        had_member_join=False,
                    )
                else:
                    overwrites = build_private_ticket_overwrites(guild, interaction.user)
                    topic = build_ticket_channel_topic(
                        spec, creator_label, interaction.user.id, created_unix
                    )
                    ticket_channel = await guild.create_text_channel(
                        name=room_name,
                        category=target_category,
                        overwrites=overwrites,
                        topic=topic,
                        reason=f"Tạo {spec.display_name} cho {creator_label}",
                    )
            except (discord.Forbidden, discord.HTTPException):
                logger.exception("Failed to create private ticket channel for user %s", interaction.user.id)
                await interaction.followup.send(
                    f"Bot chưa đủ quyền tạo phòng/kênh thoại tại danh mục **{target_cat_name}**. "
                    "Hãy kiểm tra quyền **Manage Channels** của bot rồi thử lại nhé.",
                    ephemeral=True,
                )
                return

            # Record 5-minute creation cooldown only after room creation succeeds
            self._last_created_at[interaction.user.id] = float(created_unix)

            if is_voice:
                welcome_embed = discord.Embed(
                    title=f"{spec.display_name.upper()}",
                    description=(
                        f"Chào {interaction.user.mention}, kênh thoại phỏng vấn riêng của bạn đã được khởi tạo.\n\n"
                        f"- **Chức năng:** {spec.description}\n"
                        f"- **Quyền tham gia:** Chỉ bạn cùng **Manager Department** và **Quản lí** mới có thể vào kênh và phỏng vấn.\n"
                        f"- **Lưu ý tự động xóa:** Nếu không có ai vào kênh thoại, kênh sẽ tự động xóa sau **15 phút**.\n\n"
                        "Hãy vào kênh thoại để bắt đầu phỏng vấn, hoặc bấm nút **Huỷ phòng** bên dưới nếu muốn đóng kênh."
                    ),
                    color=discord.Color.blurple(),
                )
                welcome_embed.set_footer(
                    text=f"Người tạo: {creator_label} (ID: {interaction.user.id}) • Tự động xóa sau 15 phút nếu không có ai vào kênh"
                )
                idle_hint = "Nếu không có ai vào kênh thoại, kênh sẽ tự xóa sau **15 phút**."
            else:
                welcome_embed = discord.Embed(
                    title=f"{spec.display_name.upper()}",
                    description=(
                        f"Chào {interaction.user.mention}, phòng riêng của bạn đã được khởi tạo.\n\n"
                        f"- **Chức năng:** {spec.description}\n"
                        f"- **Quyền truy cập:** Chỉ bạn cùng **Manager Department** và **Quản lí** thấy phòng này.\n"
                        f"- **Lưu ý tự động xóa:** Nếu không có bất kỳ tin nhắn nào, phòng sẽ tự động xóa sau **15 phút**.\n\n"
                        "Hãy nhắn nội dung tại đây để bắt đầu, hoặc bấm nút **Huỷ phòng** bên dưới nếu muốn đóng phòng."
                    ),
                    color=discord.Color.blurple(),
                )
                welcome_embed.set_footer(
                    text=f"Người tạo: {creator_label} (ID: {interaction.user.id}) • Tự động hủy sau 15 phút nếu không có chat"
                )
                idle_hint = "Nếu không nhắn gì, phòng sẽ tự xóa sau **15 phút**."

            await ticket_channel.send(
                content=f"{interaction.user.mention}",
                embed=welcome_embed,
                view=TicketRoomControlView(self.bot),
            )

            try:
                loop = asyncio.get_running_loop()
                self._idle_tasks[ticket_channel.id] = loop.create_task(
                    self._schedule_idle_check(ticket_channel, is_voice=is_voice)
                )
            except RuntimeError:
                pass

            await interaction.followup.send(
                f"Đã tạo **{spec.display_name}** riêng tư tại {ticket_channel.mention}!\n"
                f"-# Lưu ý: Sau **5 phút** bạn mới có thể tạo phòng mới. {idle_hint}",
                ephemeral=True,
            )
        except Exception:
            logger.exception("Unexpected error while creating ticket room for user %s", interaction.user.id)
            try:
                await interaction.followup.send(
                    "Đã xảy ra lỗi khi tạo phòng. Vui lòng thử lại sau vài giây.",
                    ephemeral=True,
                )
            except discord.HTTPException:
                pass
        finally:
            self._starting_users.discard(interaction.user.id)


class TicketPanelView(discord.ui.View):
    """Persistent 3-button menu for `/tickets`."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        super().__init__(timeout=None)
        self.bot = bot

    @discord.ui.button(
        label="1. Tạo mic phỏng vấn",
        style=discord.ButtonStyle.primary,
        custom_id="tickets:create:phong_van",
        row=0,
    )
    async def btn_interview(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        await self.bot.ticket_manager.create_ticket_room(interaction, "phong_van")

    @discord.ui.button(
        label="2. Tạo phòng thi",
        style=discord.ButtonStyle.success,
        custom_id="tickets:create:thi",
        row=0,
    )
    async def btn_exam(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        await self.bot.ticket_manager.create_ticket_room(interaction, "thi")

    @discord.ui.button(
        label="3. Tạo phòng khiếu nại riêng",
        style=discord.ButtonStyle.secondary,
        custom_id="tickets:create:khieu_nai",
        row=1,
    )
    async def btn_complaint(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        await self.bot.ticket_manager.create_ticket_room(interaction, "khieu_nai")


class ConfirmCancelTicketView(discord.ui.View):
    """Ephemeral confirmation view before deleting a private ticket text/voice channel."""

    def __init__(self, bot: "DiscordGeminiBot", channel_id: int) -> None:
        super().__init__(timeout=60)
        self.bot = bot
        self.channel_id = channel_id

    @discord.ui.button(
        label="Xác nhận huỷ phòng",
        style=discord.ButtonStyle.danger,
        emoji="✅",
    )
    async def btn_confirm(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        channel = interaction.channel
        if channel is None or getattr(channel, "id", None) != self.channel_id:
            await interaction.response.edit_message(
                content="Phòng này không còn tồn tại.",
                embed=None,
                view=None,
            )
            return

        await interaction.response.edit_message(
            content="Đang huỷ và xóa phòng...",
            embed=None,
            view=None,
        )
        task = self.bot.ticket_manager._idle_tasks.pop(self.channel_id, None)
        if task is not None and not task.done():
            task.cancel()
        self.bot.ticket_manager._channels_with_chat.discard(self.channel_id)
        self.bot.ticket_manager._voice_tickets.pop(self.channel_id, None)
        try:
            await channel.delete(reason=f"Huỷ phòng ticket theo xác nhận của {interaction.user}")
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            pass

    @discord.ui.button(
        label="Không huỷ",
        style=discord.ButtonStyle.secondary,
        emoji="❌",
    )
    async def btn_abort(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.edit_message(
            content="Đã giữ lại phòng.",
            embed=None,
            view=None,
        )


class TicketRoomControlView(discord.ui.View):
    """Persistent cancel-room button posted inside every `/tickets` text room & voice mic chat."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        super().__init__(timeout=None)
        self.bot = bot

    @discord.ui.button(
        label="Huỷ phòng",
        style=discord.ButtonStyle.danger,
        emoji="🗑️",
        custom_id="tickets:request_cancel",
    )
    async def btn_request_cancel(
        self, interaction: discord.Interaction, button: discord.ui.Button[Any]
    ) -> None:
        channel = interaction.channel
        valid_room = is_ticket_channel(
            channel,
            allowed_category_ids=(
                self.bot.config.ticket_interview_category_id,
                self.bot.config.exam_category_id,
            ),
            allowed_category_names=(
                self.bot.config.ticket_interview_category_name,
                self.bot.config.exam_category_name,
            ),
            tracked_voice_ids=set(self.bot.ticket_manager._voice_tickets.keys()),
        )
        if channel is None or not valid_room:
            await interaction.response.send_message(
                "Nút này chỉ hoạt động bên trong phòng được tạo từ `/tickets`.",
                ephemeral=True,
            )
            return

        owner_id = self.bot.ticket_manager.get_room_owner_id(
            channel, message=getattr(interaction, "message", None)
        )
        is_owner = owner_id is not None and interaction.user.id == owner_id
        if not is_owner and not self.bot.is_api_manager(interaction.user):
            await interaction.response.send_message(
                "Chỉ người tạo phòng hoặc Quản lí / Manager Department mới có thể huỷ phòng này.",
                ephemeral=True,
            )
            return

        confirm_embed = discord.Embed(
            title="XÁC NHẬN HUỶ PHÒNG",
            description=(
                "Bạn có chắc chắn muốn **huỷ phòng này** không?\n"
                "Kênh và toàn bộ nội dung trong phòng sẽ bị xóa vĩnh viễn và không thể khôi phục."
            ),
            color=discord.Color.red(),
        )
        await interaction.response.send_message(
            embed=confirm_embed,
            view=ConfirmCancelTicketView(self.bot, channel.id),
            ephemeral=True,
        )
