"""Discord UI Views and Modals for the 3-day event mission system."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

import discord

from src.events import (
    TIER_INFO,
    ActiveMission,
    format_log_card,
    format_mission_card,
    format_public_result,
)

if TYPE_CHECKING:
    from src.bot import DiscordGeminiBot


logger = logging.getLogger(__name__)


def _format_cooldown(seconds: int) -> str:
    mins, secs = divmod(max(0, seconds), 60)
    if mins:
        return f"{mins} phút {secs} giây"
    return f"{secs} giây"


async def _fetch_text_channel(bot: "DiscordGeminiBot", channel_id: int | None):
    if channel_id is None:
        return None
    channel = bot.get_channel(channel_id)
    if channel is None:
        try:
            channel = await bot.fetch_channel(channel_id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return None
    return channel


async def _update_log_message(
    bot: "DiscordGeminiBot",
    mission: ActiveMission,
    status_label: str,
    *,
    view: discord.ui.View | None = None,
) -> None:
    """Update the existing mission log message in #log-ai if present."""
    if not mission.log_message_id:
        return
    log_channel = await _fetch_text_channel(bot, bot.config.event_log_channel_id)
    if log_channel is None:
        return
    try:
        log_msg = await log_channel.fetch_message(mission.log_message_id)
        points = bot.event_store.get_player_points(mission.character_name)
        content = format_log_card(mission, points, status_label)
        total = len(mission.proof_urls)
        start_idx = max(0, total - 10)
        embeds = []
        for idx, url in enumerate(mission.proof_urls[start_idx:], start_idx + 1):
            emb = discord.Embed(title=f"Ảnh bằng chứng #{idx}", color=discord.Color.blue())
            emb.set_image(url=url)
            embeds.append(emb)
        await log_msg.edit(content=content, embeds=embeds, view=view)
    except (discord.NotFound, discord.Forbidden, discord.HTTPException):
        logger.warning("Could not edit event log message %s", mission.log_message_id)


async def _send_public_event_notice(
    bot: "DiscordGeminiBot",
    mission: ActiveMission,
    *,
    status_label: str,
    actor_name: str,
    reason: str | None = None,
    view: discord.ui.View | None = None,
) -> None:
    """Post approval / rejection / cancellation announcement to #nhan-nv-su-kien."""
    event_channel = await _fetch_text_channel(bot, bot.config.event_channel_id)
    if event_channel is None:
        return
    content = format_public_result(
        mission,
        status_label=status_label,
        actor_name=actor_name,
        reason=reason,
    )
    try:
        await event_channel.send(content=content, view=view)
    except (discord.Forbidden, discord.HTTPException):
        logger.warning("Could not send public event notice to channel %s", bot.config.event_channel_id)


class CharacterNameModal(discord.ui.Modal, title="Nhập tên nhân vật nhận nhiệm vụ"):
    """Modal asking the player for their in-game character name (with underscore)."""

    character_name = discord.ui.TextInput(
        label="Tên nhân vật (nhập có dấu _)",
        placeholder="Ví dụ: Vo_Tien hoặc Luon_Dung",
        required=True,
        min_length=3,
        max_length=40,
    )

    def __init__(self, bot: "DiscordGeminiBot", tier: str) -> None:
        super().__init__()
        self.bot = bot
        self.tier = tier

    async def on_submit(self, interaction: discord.Interaction) -> None:
        store = self.bot.event_store
        if not store.is_event_open():
            await interaction.response.send_message(
                "Sự kiện hiện đã kết thúc hoặc chưa được mở.", ephemeral=True
            )
            return

        if store.get_active_mission(interaction.user.id) is not None:
            await interaction.response.send_message(
                "Bạn đang có nhiệm vụ chưa hoàn thành! Chỉ được nhận 1 nhiệm vụ mỗi lần.",
                ephemeral=True,
            )
            return

        cd = store.get_cooldown_remaining(interaction.user.id)
        if cd > 0:
            await interaction.response.send_message(
                f"Bạn vừa hủy nhiệm vụ, vui lòng đợi thêm **{_format_cooldown(cd)}** để nhận nhiệm vụ mới.",
                ephemeral=True,
            )
            return

        name = self.character_name.value.strip()
        if "_" not in name or " " in name:
            await interaction.response.send_message(
                "Vui lòng nhập đúng tên nhân vật **có dấu `_`** và không chứa khoảng trắng (ví dụ: `Vo_Tien`).",
                ephemeral=True,
            )
            return

        tier_short = TIER_INFO[self.tier]["short"]
        await interaction.response.send_message(
            f"🎲 Đang quay ngẫu nhiên nhiệm vụ **{tier_short}** cho **{name}**...",
            ephemeral=True,
        )
        await asyncio.sleep(2.5)

        mission = await store.create_mission(
            user_id=interaction.user.id,
            discord_name=str(interaction.user),
            character_name=name,
            tier=self.tier,
        )
        points = store.get_player_points(name)
        card = format_mission_card(mission, points, confirmed=False)
        view = MissionDecisionView(self.bot, mission.mission_id, confirmed=False)
        await interaction.edit_original_response(content=card, view=view)


class MissionDecisionView(discord.ui.View):
    """Ephemeral Confirm / Cancel buttons attached to a newly rolled mission."""

    def __init__(
        self,
        bot: "DiscordGeminiBot",
        mission_id: str,
        *,
        confirmed: bool = False,
    ) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.mission_id = mission_id

        if not confirmed:
            confirm_btn = discord.ui.Button(
                label="XÁC NHẬN",
                emoji="✅",
                style=discord.ButtonStyle.success,
                custom_id=f"ev_confirm:{mission_id}",
            )
            confirm_btn.callback = self._on_confirm
            self.add_item(confirm_btn)

        cancel_btn = discord.ui.Button(
            label="HỦY BỎ",
            emoji="❌",
            style=discord.ButtonStyle.danger,
            custom_id=f"ev_cancel:{mission_id}",
        )
        cancel_btn.callback = self._on_cancel
        self.add_item(cancel_btn)

    async def _on_confirm(self, interaction: discord.Interaction) -> None:
        store = self.bot.event_store
        mission = store.find_mission_by_id(self.mission_id)
        if mission is None or mission.user_id != interaction.user.id:
            await interaction.response.send_message(
                "Nhiệm vụ này không còn tồn tại hoặc không thuộc về bạn.", ephemeral=True
            )
            return
        if mission.status != "offered":
            await interaction.response.send_message(
                "Nhiệm vụ này đã được xác nhận trước đó rồi.", ephemeral=True
            )
            return

        await interaction.response.defer(ephemeral=True)
        points = store.get_player_points(mission.character_name)
        log_msg_id: int | None = None
        log_channel = await _fetch_text_channel(self.bot, self.bot.config.event_log_channel_id)
        if log_channel is not None:
            try:
                mission.status = "accepted"
                sent_log = await log_channel.send(
                    format_log_card(mission, points, "Đã nhận và đang làm")
                )
                log_msg_id = sent_log.id
            except (discord.Forbidden, discord.HTTPException):
                logger.warning("Failed to post accepted mission to #log-ai")

        await store.accept_mission(self.mission_id, log_message_id=log_msg_id)
        confirmed_card = format_mission_card(mission, points, confirmed=True)
        await interaction.edit_original_response(
            content=confirmed_card,
            view=MissionDecisionView(self.bot, self.mission_id, confirmed=True),
        )

    async def _on_cancel(self, interaction: discord.Interaction) -> None:
        store = self.bot.event_store
        mission = store.find_mission_by_id(self.mission_id)
        if mission is None or mission.user_id != interaction.user.id:
            await interaction.response.send_message(
                "Nhiệm vụ này đã bị hủy hoặc không thuộc về bạn.", ephemeral=True
            )
            return

        cancelled = await store.cancel_mission(interaction.user.id)
        if cancelled and cancelled.log_message_id:
            await _update_log_message(self.bot, cancelled, "Đã hủy", view=None)
            await _send_public_event_notice(
                self.bot,
                cancelled,
                status_label="Hủy nhiệm vụ",
                actor_name=str(interaction.user),
            )

        await interaction.response.edit_message(
            content="✅ **BẠN ĐÃ HỦY NHIỆM VỤ THÀNH CÔNG , ĐỢI 10 PHÚT SAU ĐỂ CÓ THỂ NHẬN NHIỆM VỤ KHÁC !**",
            view=None,
        )


class RejectReasonModal(discord.ui.Modal, title="Nhập lý do không duyệt nhiệm vụ"):
    """Modal for a manager to enter the rejection reason."""

    reason = discord.ui.TextInput(
        label="Lý do không duyệt",
        placeholder="Ví dụ: Ảnh mờ, thiếu ngày/giờ hoặc chưa đủ yêu cầu...",
        style=discord.TextStyle.paragraph,
        required=True,
        max_length=300,
    )

    def __init__(self, bot: "DiscordGeminiBot", mission_id: str) -> None:
        super().__init__()
        self.bot = bot
        self.mission_id = mission_id

    async def on_submit(self, interaction: discord.Interaction) -> None:
        store = self.bot.event_store
        mission = await store.reject_mission(self.mission_id, self.reason.value)
        if mission is None:
            await interaction.response.send_message(
                "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
            )
            return

        await interaction.response.defer(ephemeral=True)
        await _update_log_message(self.bot, mission, "Không duyệt", view=None)
        await _send_public_event_notice(
            self.bot,
            mission,
            status_label="Không duyệt",
            actor_name=str(interaction.user),
            reason=mission.reject_reason,
            view=RejectedActionView(self.bot, mission.mission_id),
        )
        await interaction.followup.send(
            f"Đã từ chối nhiệm vụ của **{mission.character_name}**.", ephemeral=True
        )


class RejectedActionView(discord.ui.View):
    """Buttons on a rejected notice allowing the player to supplement proof or cancel."""

    def __init__(self, bot: "DiscordGeminiBot", mission_id: str) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.mission_id = mission_id

        supplement_btn = discord.ui.Button(
            label="Bổ sung bằng chứng",
            emoji="📎",
            style=discord.ButtonStyle.primary,
            custom_id=f"ev_supp:{mission_id}",
        )
        supplement_btn.callback = self._on_supplement
        self.add_item(supplement_btn)

        cancel_btn = discord.ui.Button(
            label="Hủy nhiệm vụ",
            emoji="❌",
            style=discord.ButtonStyle.danger,
            custom_id=f"ev_rejcancel:{mission_id}",
        )
        cancel_btn.callback = self._on_cancel
        self.add_item(cancel_btn)

    async def _on_supplement(self, interaction: discord.Interaction) -> None:
        mission = self.bot.event_store.find_mission_by_id(self.mission_id)
        if mission is None or mission.user_id != interaction.user.id:
            await interaction.response.send_message(
                "Chỉ thành viên nhận nhiệm vụ này mới có thể bổ sung bằng chứng.",
                ephemeral=True,
            )
            return
        await interaction.response.send_message(
            "👉 Hãy dùng lệnh **`/nopanh`** và chọn ảnh bằng chứng bổ sung (tối đa 5 ảnh cùng lúc, chỉ mình bạn thấy). "
            "Bot sẽ tự động cập nhật lại đơn sang **Đang chờ duyệt** trong kênh log!",
            ephemeral=True,
        )

    async def _on_cancel(self, interaction: discord.Interaction) -> None:
        mission = self.bot.event_store.find_mission_by_id(self.mission_id)
        if mission is None or mission.user_id != interaction.user.id:
            await interaction.response.send_message(
                "Chỉ thành viên nhận nhiệm vụ này mới có thể hủy.", ephemeral=True
            )
            return

        cancelled = await self.bot.event_store.cancel_mission(interaction.user.id)
        if cancelled:
            await _update_log_message(self.bot, cancelled, "Đã hủy", view=None)

        await interaction.response.edit_message(
            content=format_public_result(
                mission,
                status_label="Hủy nhiệm vụ",
                actor_name=str(interaction.user),
            ),
            view=None,
        )
        await interaction.followup.send(
            "✅ **BẠN ĐÃ HỦY NHIỆM VỤ THÀNH CÔNG , ĐỢI 10 PHÚT SAU ĐỂ CÓ THỂ NHẬN NHIỆM VỤ KHÁC !**",
            ephemeral=True,
        )


class ReviewMissionView(discord.ui.View):
    """Manager-only Approve / Reject buttons posted under pending proof in #log-ai."""

    def __init__(self, bot: "DiscordGeminiBot", mission_id: str) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.mission_id = mission_id

        approve_btn = discord.ui.Button(
            label="DUYỆT",
            emoji="✅",
            style=discord.ButtonStyle.success,
            custom_id=f"ev_approve:{mission_id}",
        )
        approve_btn.callback = self._on_approve
        self.add_item(approve_btn)

        reject_btn = discord.ui.Button(
            label="KHÔNG DUYỆT",
            emoji="❌",
            style=discord.ButtonStyle.danger,
            custom_id=f"ev_reject:{mission_id}",
        )
        reject_btn.callback = self._on_reject
        self.add_item(reject_btn)

    async def _on_approve(self, interaction: discord.Interaction) -> None:
        if not self.bot.is_event_manager(interaction.user):
            await interaction.response.send_message(
                "Chỉ Role **Manager Department** hoặc **Người quản lí** mới có thể duyệt nhiệm vụ.",
                ephemeral=True,
            )
            return

        result = await self.bot.event_store.approve_mission(self.mission_id)
        if result is None:
            await interaction.response.send_message(
                "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
            )
            return

        mission, _player = result
        await interaction.response.defer(ephemeral=True)
        await _update_log_message(self.bot, mission, "Được Duyệt", view=None)
        await _send_public_event_notice(
            self.bot,
            mission,
            status_label="Được Duyệt",
            actor_name=str(interaction.user),
        )
        await interaction.followup.send(
            f"✅ Đã duyệt nhiệm vụ cho **{mission.character_name}** (+{mission.points:g} điểm thi đua).",
            ephemeral=True,
        )

    async def _on_reject(self, interaction: discord.Interaction) -> None:
        if not self.bot.is_event_manager(interaction.user):
            await interaction.response.send_message(
                "Chỉ Role **Manager Department** hoặc **Người quản lí** mới có thể tương tác nút này.",
                ephemeral=True,
            )
            return

        mission = self.bot.event_store.find_mission_by_id(self.mission_id)
        if mission is None:
            await interaction.response.send_message(
                "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
            )
            return

        await interaction.response.send_modal(RejectReasonModal(self.bot, self.mission_id))


class EventPanelView(discord.ui.View):
    """Persistent 1 / 2 / 3 buttons attached to the event opening message."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        super().__init__(timeout=None)
        self.bot = bot

    async def _open_modal(self, interaction: discord.Interaction, tier: str) -> None:
        store = self.bot.event_store
        if not store.is_event_open():
            await interaction.response.send_message(
                "Sự kiện hiện đã kết thúc hoặc chưa mở.", ephemeral=True
            )
            return

        if store.get_active_mission(interaction.user.id) is not None:
            await interaction.response.send_message(
                "Bạn đang có nhiệm vụ chưa hoàn thành! Chỉ được nhận 1 nhiệm vụ mỗi lần.",
                ephemeral=True,
            )
            return

        cd = store.get_cooldown_remaining(interaction.user.id)
        if cd > 0:
            await interaction.response.send_message(
                f"Bạn vừa hủy nhiệm vụ, vui lòng đợi thêm **{_format_cooldown(cd)}** để nhận nhiệm vụ mới.",
                ephemeral=True,
            )
            return

        await interaction.response.send_modal(CharacterNameModal(self.bot, tier))

    @discord.ui.button(
        label="Nhiệm vụ dễ",
        emoji="1️⃣",
        style=discord.ButtonStyle.success,
        custom_id="event:pick:easy",
    )
    async def easy_button(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self._open_modal(interaction, "easy")

    @discord.ui.button(
        label="Nhiệm vụ khó",
        emoji="2️⃣",
        style=discord.ButtonStyle.primary,
        custom_id="event:pick:hard",
    )
    async def hard_button(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self._open_modal(interaction, "hard")

    @discord.ui.button(
        label="Nhiệm vụ siêu khó",
        emoji="3️⃣",
        style=discord.ButtonStyle.danger,
        custom_id="event:pick:super_hard",
    )
    async def super_hard_button(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ) -> None:
        await self._open_modal(interaction, "super_hard")


class DynamicEventButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"ev_(?P<action>approve|reject|supp|rejcancel|confirm|cancel):(?P<mission_id>[a-f0-9]+)",
):
    """Handles dynamic mission button clicks cleanly even after bot restarts."""

    def __init__(self, action: str, mission_id: str) -> None:
        super().__init__(
            discord.ui.Button(
                label=action,
                custom_id=f"ev_{action}:{mission_id}",
            )
        )
        self.action = action
        self.mission_id = mission_id

    @classmethod
    async def from_custom_id(
        cls,
        _interaction: discord.Interaction,
        _item: discord.ui.Item,
        match: re.Match[str],
    ) -> "DynamicEventButton":
        return cls(match.group("action"), match.group("mission_id"))

    async def callback(self, interaction: discord.Interaction) -> None:
        bot: DiscordGeminiBot = interaction.client  # type: ignore[assignment]
        if self.action == "approve":
            await ReviewMissionView(bot, self.mission_id)._on_approve(interaction)
        elif self.action == "reject":
            await ReviewMissionView(bot, self.mission_id)._on_reject(interaction)
        elif self.action == "supp":
            await RejectedActionView(bot, self.mission_id)._on_supplement(interaction)
        elif self.action == "rejcancel":
            await RejectedActionView(bot, self.mission_id)._on_cancel(interaction)
        elif self.action == "confirm":
            await MissionDecisionView(bot, self.mission_id)._on_confirm(interaction)
        elif self.action == "cancel":
            await MissionDecisionView(bot, self.mission_id)._on_cancel(interaction)
