"""Private Ticket Room system (`/tickets`) for interviews, exams, and private complaints."""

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
TICKET_CREATE_COOLDOWN_SECONDS = 5 * 60  # 5 minutes per user between room creations
TICKET_IDLE_DELETE_SECONDS = 15 * 60  # 15 minutes auto-delete if nobody chats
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


TICKET_TYPES: dict[str, TicketTypeSpec] = {
    "phong_van": TicketTypeSpec(
        key="phong_van",
        number=1,
        display_name="Phòng phỏng vấn",
        slug="phong-van",
        button_label="1. Tạo phòng phỏng vấn",
        required_role="member",
        required_role_label="Member",
        description="Phòng phỏng vấn riêng giữa người tạo và Quản lí / Manager Department.",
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
    ),
}


def format_ticket_menu_text() -> str:
    """Render the exact `/tickets` menu prompt."""
    return (
        "**MENU TẠO PHÒNG**\n"
        "1. Tạo phòng phỏng vấn.\n"
        "2. Tạo phòng thi.\n"
        "3. Tạo phòng khiếu nại riêng."
    )


def format_ticket_channel_name(
    creator_name: str,
    type_key: str,
    *,
    fallback_id: int = 0,
) -> str:
    """Format private ticket channel name as `#(ten-nguoi-tao)-(chuc-nang-phong)`."""
    spec = TICKET_TYPES.get(type_key)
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


def is_ticket_channel(channel: Any) -> bool:
    """Return True if ``channel`` is a private ticket room created via `/tickets`."""
    topic = getattr(channel, "topic", None) or ""
    return topic.startswith(TICKET_TOPIC_PREFIX)


def extract_ticket_owner_id(channel: Any) -> int | None:
    """Extract the creator's Discord user ID from a `/tickets` room topic."""
    if not is_ticket_channel(channel):
        return None
    topic = getattr(channel, "topic", None) or ""
    match = _TICKET_OWNER_RE.search(topic)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def extract_ticket_created_timestamp(channel: Any) -> int | None:
    """Extract Unix creation timestamp from a `/tickets` room topic."""
    if not is_ticket_channel(channel):
        return None
    topic = getattr(channel, "topic", None) or ""
    match = _TICKET_CREATED_RE.search(topic)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def has_required_ticket_role(user: Any, required_role: str) -> bool:
    """Strictly check whether ``user`` holds a Discord role matching ``required_role``."""
    req_low = unicodedata.normalize("NFKC", required_role or "").strip().lower()
    if not req_low:
        return True
    roles = getattr(user, "roles", None) or ()
    for role in roles:
        role_name = unicodedata.normalize("NFKC", (getattr(role, "name", "") or "")).strip().lower()
        if req_low in role_name:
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
    """Restrict room visibility strictly to creator, Manager Department, Quản lí, and bot."""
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


class TicketManager:
    """Manages `/tickets` private rooms, 5-minute creation cooldown, and 15-minute idle deletion."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        self.bot = bot
        self._last_created_at: dict[int, float] = {}
        self._starting_users: set[int] = set()
        self._channels_with_chat: set[int] = set()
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

    def record_room_message(self, message: discord.Message) -> bool:
        """Track human chat activity inside `/tickets` channels so active rooms are not auto-deleted."""
        channel = getattr(message, "channel", None)
        if not is_ticket_channel(channel):
            return False
        if not getattr(message.author, "bot", False):
            ch_id = getattr(channel, "id", None)
            if ch_id is not None:
                self._channels_with_chat.add(ch_id)
                task = self._idle_tasks.pop(ch_id, None)
                if task is not None and not task.done():
                    task.cancel()
        return True

    def start_cleanup_loop(self) -> None:
        """Start background sweeper that removes empty `/tickets` rooms after 15 minutes."""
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
            # If we cannot read history, err on the side of not deleting unexpectedly
            return True
        return False

    async def sweep_idle_ticket_rooms(self, *, now_unix: int | None = None) -> int:
        """Delete any `/tickets` TextChannel with no human chat for >= 15 minutes."""
        now_ts = int(time.time()) if now_unix is None else now_unix
        deleted = 0
        for guild in getattr(self.bot, "guilds", None) or ():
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
        if deleted:
            logger.info("Auto-deleted %d idle /tickets room(s) after 15 minutes", deleted)
        return deleted

    async def _schedule_idle_check(
        self,
        channel: discord.TextChannel,
        *,
        delay_seconds: int = TICKET_IDLE_DELETE_SECONDS,
    ) -> None:
        """Sleep ``delay_seconds`` and delete ``channel`` if no non-bot user chatted."""
        try:
            await asyncio.sleep(delay_seconds)
            if await self._channel_has_human_chat(channel):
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
        """Validate role & 5-minute cooldown, create private channel in PHÒNG MÔ PHỔNG, and post controls."""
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
            target_category = (
                resolve_exam_category(
                    guild,
                    self.bot.config.exam_category_id,
                    self.bot.config.exam_category_name,
                )
                or getattr(channel, "category", None)
            )
            created_unix = int(time.time())
            overwrites = build_private_ticket_overwrites(guild, interaction.user)
            topic = build_ticket_channel_topic(
                spec, creator_label, interaction.user.id, created_unix
            )

            try:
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
                    "Bot chưa đủ quyền tạo phòng riêng tại danh mục **PHÒNG MÔ PHỔNG**. "
                    "Hãy kiểm tra quyền **Manage Channels** của bot rồi thử lại nhé.",
                    ephemeral=True,
                )
                return

            # Record 5-minute creation cooldown only after room creation succeeds
            self._last_created_at[interaction.user.id] = float(created_unix)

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
            welcome_embed.set_footer(text=f"Người tạo: {creator_label} • Tự động hủy sau 15 phút nếu không có chat")

            await ticket_channel.send(
                content=f"{interaction.user.mention}",
                embed=welcome_embed,
                view=TicketRoomControlView(self.bot),
            )

            try:
                loop = asyncio.get_running_loop()
                self._idle_tasks[ticket_channel.id] = loop.create_task(
                    self._schedule_idle_check(ticket_channel)
                )
            except RuntimeError:
                pass

            await interaction.followup.send(
                f"Đã tạo **{spec.display_name}** riêng tư tại {ticket_channel.mention}!\n"
                "-# Lưu ý: Sau **5 phút** bạn mới có thể tạo phòng mới. Nếu không nhắn gì, phòng sẽ tự xóa sau **15 phút**.",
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
        label="1. Tạo phòng phỏng vấn",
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
    """Ephemeral confirmation view before deleting a private ticket channel."""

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
    """Persistent cancel-room button posted inside every `/tickets` channel."""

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
        if channel is None or not is_ticket_channel(channel):
            await interaction.response.send_message(
                "Nút này chỉ hoạt động bên trong phòng được tạo từ `/tickets`.",
                ephemeral=True,
            )
            return

        owner_id = extract_ticket_owner_id(channel)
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
                "Toàn bộ tin nhắn trong phòng sẽ bị xóa vĩnh viễn và không thể khôi phục."
            ),
            color=discord.Color.red(),
        )
        await interaction.response.send_message(
            embed=confirm_embed,
            view=ConfirmCancelTicketView(self.bot, channel.id),
            ephemeral=True,
        )
