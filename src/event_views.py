"""Discord UI Views and Modals for the 3-day event mission system."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

import discord

from src.events import (
    TIER_INFO,
    VN_TZ,
    ActiveMission,
    format_log_card,
    format_mission_card,
    format_points,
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


MAX_EMBEDS_PER_MESSAGE = 10

MISSION_STATUS_LABELS: dict[str, str] = {
    "offered": "⏳ Chờ xác nhận nhận",
    "accepted": "🛠️ Đang làm (chưa bấm DONE)",
    "pending_review": "🕒 Đang chờ duyệt",
    "rejected": "📝 Cần bổ sung ảnh",
    "approved": "✅ Được Duyệt",
    "cancelled": "❌ Đã tự hủy",
    "manager_cancelled": "❌ Bị quản lí hủy",
}


def _build_proof_embed_pages(proof_urls: list[str]) -> list[list[discord.Embed]]:
    """Split proof image URLs into Discord-safe pages of up to 10 embeds each."""
    pages: list[list[discord.Embed]] = []
    for start in range(0, len(proof_urls), MAX_EMBEDS_PER_MESSAGE):
        batch = proof_urls[start : start + MAX_EMBEDS_PER_MESSAGE]
        embeds = []
        for offset, url in enumerate(batch, start + 1):
            emb = discord.Embed(title=f"Ảnh bằng chứng #{offset}", color=discord.Color.blue())
            emb.set_image(url=url)
            embeds.append(emb)
        pages.append(embeds)
    return pages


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
        pages = _build_proof_embed_pages(mission.proof_urls)
        embeds = pages[0] if pages else []
        await log_msg.edit(content=content, embeds=embeds, view=view)
    except (discord.NotFound, discord.Forbidden, discord.HTTPException):
        logger.warning("Could not edit event log message %s", mission.log_message_id)


async def _sync_proof_log_messages(
    bot: "DiscordGeminiBot",
    mission: ActiveMission,
    status_label: str,
    *,
    view: discord.ui.View | None = None,
) -> None:
    """Create or update main and overflow (#11+) proof log messages in #log-ai."""
    log_channel = await _fetch_text_channel(bot, bot.config.event_log_channel_id)
    if log_channel is None:
        return

    points = bot.event_store.get_player_points(mission.character_name)
    content = format_log_card(mission, points, status_label)
    pages = _build_proof_embed_pages(mission.proof_urls)
    first_embeds = pages[0] if pages else []
    changed = False
    main_msg = None

    if mission.log_message_id:
        try:
            main_msg = await log_channel.fetch_message(mission.log_message_id)
            await main_msg.edit(content=content, embeds=first_embeds, view=view)
        except discord.NotFound:
            logger.warning("Main event log message %s was deleted; reposting", mission.log_message_id)
            mission.log_message_id = None
            main_msg = None
        except (discord.Forbidden, discord.HTTPException):
            logger.warning("Could not edit main event log message %s", mission.log_message_id)
            main_msg = None

    if main_msg is None and not mission.log_message_id:
        try:
            main_msg = await log_channel.send(content=content, embeds=first_embeds, view=view)
            mission.log_message_id = main_msg.id
            changed = True
        except (discord.Forbidden, discord.HTTPException):
            logger.warning("Could not send main event log message to #log-ai")
            return

    total = len(mission.proof_urls)
    extra_pages = pages[1:]
    for page_idx, embeds in enumerate(extra_pages):
        start_num = (page_idx + 1) * MAX_EMBEDS_PER_MESSAGE + 1
        end_num = start_num + len(embeds) - 1
        extra_header = (
            f"### 📎 Ảnh bằng chứng bổ sung (`#{start_num}`–`#{end_num}` / `{total}` ảnh)\n"
            f"-# Thành viên: **{mission.character_name}** (<@{mission.user_id}>)"
        )
        if page_idx < len(mission.extra_log_message_ids):
            existing_id = mission.extra_log_message_ids[page_idx]
            try:
                extra_msg = await log_channel.fetch_message(existing_id)
                await extra_msg.edit(content=extra_header, embeds=embeds)
                continue
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                logger.warning("Could not edit overflow proof message %s; reposting", existing_id)

        try:
            send_kwargs: dict[str, object] = {"content": extra_header, "embeds": embeds}
            if main_msg is not None:
                send_kwargs["reference"] = main_msg
                send_kwargs["mention_author"] = False
            sent_extra = await log_channel.send(**send_kwargs)
            if page_idx < len(mission.extra_log_message_ids):
                mission.extra_log_message_ids[page_idx] = sent_extra.id
            else:
                mission.extra_log_message_ids.append(sent_extra.id)
            changed = True
        except (discord.Forbidden, discord.HTTPException):
            logger.warning("Could not send overflow proof page #%d to #log-ai", page_idx + 2)

    if changed:
        await bot.event_store.save()


async def _send_public_event_notice(
    bot: "DiscordGeminiBot",
    mission: ActiveMission,
    *,
    status_label: str,
    actor_name: str,
    reason: str | None = None,
    view: discord.ui.View | None = None,
) -> None:
    """Post approval / rejection / cancellation announcement to #khu-vuc-su-kien."""
    target_channel_id = (
        bot.config.event_result_channel_id
        if bot.config.event_result_channel_id is not None
        else bot.config.event_channel_id
    )
    result_channel = await _fetch_text_channel(bot, target_channel_id)
    if result_channel is None:
        return
    content = format_public_result(
        mission,
        status_label=status_label,
        actor_name=actor_name,
        reason=reason,
    )
    try:
        await result_channel.send(content=content, view=view)
    except (discord.Forbidden, discord.HTTPException):
        logger.warning("Could not send public event notice to channel %s", target_channel_id)


async def _handle_confirm_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    """Handle Confirm button click atomically so double-clicks cannot duplicate missions."""
    store = bot.event_store
    mission = store.find_mission_by_id(mission_id)
    if mission is None or mission.user_id != interaction.user.id:
        await interaction.response.send_message(
            "Nhiệm vụ này không còn tồn tại hoặc không thuộc về bạn.", ephemeral=True
        )
        return
    if mission.status != "offered":
        await interaction.response.send_message(
            "Nhiệm vụ này đã được xác nhận trước đó rồi! Hãy hoàn thành và dùng `/nopanh` nhé.",
            ephemeral=True,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đang xử lý xác nhận nhiệm vụ của bạn, vui lòng không bấm lặp lại!",
            ephemeral=True,
        )
        return

    bot._event_processing_missions.add(mission_id)
    try:
        await interaction.response.defer(ephemeral=True)
        points = store.get_player_points(mission.character_name)
        log_msg_id: int | None = None
        log_channel = await _fetch_text_channel(bot, bot.config.event_log_channel_id)
        if log_channel is not None:
            try:
                mission.status = "accepted"
                sent_log = await log_channel.send(
                    format_log_card(mission, points, "Đã nhận và đang làm")
                )
                log_msg_id = sent_log.id
            except (discord.Forbidden, discord.HTTPException):
                logger.warning("Failed to post accepted mission to #log-ai")

        await store.accept_mission(mission_id, log_message_id=log_msg_id)
        confirmed_card = format_mission_card(mission, points, confirmed=True)
        await interaction.edit_original_response(
            content=confirmed_card,
            view=MissionDecisionView(bot, mission_id, confirmed=True),
        )
    finally:
        bot._event_processing_missions.discard(mission_id)


async def _handle_cancel_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    """Ask for confirmation before cancelling a mission (5-minute cooldown warning)."""
    store = bot.event_store
    mission = store.find_mission_by_id(mission_id)
    if mission is None or mission.user_id != interaction.user.id:
        await interaction.response.send_message(
            "Nhiệm vụ này đã bị hủy hoặc không thuộc về bạn.", ephemeral=True
        )
        return
    if mission.status == "pending_review":
        await interaction.response.send_message(
            "⚠️ Đơn nhiệm vụ này đã được xác nhận **DONE** và đang chờ quản lí duyệt — không thể hủy bằng nút này nữa!",
            ephemeral=True,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.", ephemeral=True
        )
        return

    await interaction.response.send_message(
        "### ⚠️ Xác nhận hủy nhiệm vụ\n"
        "> Bạn chắc chắn là muốn **hủy nhiệm vụ này** và đợi **5 phút** để nhận nhiệm vụ mới không?\n"
        "-# Bấm **XÁC NHẬN** để hủy nhiệm vụ, hoặc bấm **HỦY** để giữ lại nhiệm vụ hiện tại.",
        view=ConfirmCancelMissionView(bot, mission_id, from_rejected=False),
        ephemeral=True,
    )


async def _execute_cancel_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    """Execute confirmed mission cancellation and apply 5-minute cooldown."""
    store = bot.event_store
    mission = store.find_mission_by_id(mission_id)
    if mission is None or mission.user_id != interaction.user.id:
        await interaction.response.edit_message(
            content="Nhiệm vụ này đã bị hủy hoặc không thuộc về bạn.", view=None
        )
        return
    if mission.status == "pending_review":
        await interaction.response.edit_message(
            content="⚠️ Đơn nhiệm vụ này đã được xác nhận **DONE** và đang chờ quản lí duyệt — không thể hủy bằng nút này nữa!",
            view=None,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.", ephemeral=True
        )
        return

    bot._event_processing_missions.add(mission_id)
    try:
        await interaction.response.defer(ephemeral=True)
        cancelled = await store.cancel_mission(interaction.user.id, mission_id=mission_id)
        if cancelled is None:
            await interaction.edit_original_response(
                content="Nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", view=None
            )
            return

        if cancelled.log_message_id:
            await _update_log_message(bot, cancelled, "Đã hủy", view=None)
            await _send_public_event_notice(
                bot,
                cancelled,
                status_label="Hủy nhiệm vụ",
                actor_name=str(interaction.user),
            )

        await interaction.edit_original_response(
            content=(
                "### ❌ Đã hủy nhiệm vụ\n"
                "> Bạn đã hủy nhiệm vụ thành công. Vui lòng đợi **5 phút** trước khi nhận nhiệm vụ mới."
            ),
            view=None,
        )
    finally:
        bot._event_processing_missions.discard(mission_id)


async def _handle_abort_cancel(
    _bot: "DiscordGeminiBot",
    _mission_id: str,
    interaction: discord.Interaction,
) -> None:
    """Abort the cancel confirmation dialog and keep the mission active."""
    await interaction.response.edit_message(
        content="### ✅ Đã hủy thao tác\n> Nhiệm vụ của bạn vẫn được giữ nguyên — bạn có thể tiếp tục hoàn thành bình thường!",
        view=None,
    )


async def _handle_done_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    """Confirm DONE after proof upload -> moves mission to pending_review and unlocks new missions."""
    store = bot.event_store
    mission = store.find_mission_by_id(mission_id)
    if mission is None or mission.user_id != interaction.user.id:
        await interaction.response.send_message(
            "Nhiệm vụ này không còn tồn tại hoặc không thuộc về bạn.", ephemeral=True
        )
        return
    if mission.status == "pending_review":
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đã được xác nhận **DONE** và đang chờ quản lí duyệt rồi! Bạn có thể nhận nhiệm vụ mới ngay bây giờ.",
            ephemeral=True,
        )
        return
    if mission.status not in ("accepted", "rejected"):
        await interaction.response.send_message(
            "Hãy bấm **XÁC NHẬN** nhiệm vụ và nộp ảnh bằng `/nopanh` trước khi bấm **DONE** nhé.",
            ephemeral=True,
        )
        return
    if not mission.proof_urls:
        await interaction.response.send_message(
            "### ⚠️ Bạn chưa nộp ảnh bằng chứng nào\n"
            "> Hãy dùng lệnh `/nopanh` để nộp ảnh hoàn thành nhiệm vụ trước, sau đó mới bấm **`✅ XÁC NHẬN DONE`** nhé!",
            ephemeral=True,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.", ephemeral=True
        )
        return

    bot._event_processing_missions.add(mission_id)
    try:
        await interaction.response.defer(ephemeral=True)
        done_mission = await store.mark_mission_done(mission_id, interaction.user.id)
        if done_mission is None:
            await interaction.followup.send(
                "Không thể xác nhận DONE cho đơn nhiệm vụ này.", ephemeral=True
            )
            return

        if bot._event_supplement_targets.get(interaction.user.id) == mission_id:
            bot._event_supplement_targets.pop(interaction.user.id, None)

        review_view = ReviewMissionView(bot, done_mission.mission_id)
        await _sync_proof_log_messages(bot, done_mission, "Đang chờ duyệt", view=review_view)

        pending_cnt = store.get_pending_review_count(interaction.user.id)
        await interaction.edit_original_response(
            content=(
                "### ✅ Đã xác nhận DONE — Đơn đang chờ duyệt!\n"
                f"> **Thành viên:** `{done_mission.character_name}` · **Mã đơn:** `{done_mission.mission_id}`\n"
                f"> **Bằng chứng đã nộp:** **{len(done_mission.proof_urls)} ảnh** · **Trạng thái:** **Đang chờ duyệt**\n"
                f"> 🎉 **Bạn đã được mở khóa!** Bạn có thể nhận ngay nhiệm vụ tiếp theo không giới hạn *(hiện đang có **{pending_cnt}** đơn chờ duyệt)*."
            ),
            view=None,
        )
    finally:
        bot._event_processing_missions.discard(mission_id)


async def _handle_supplement_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    mission = bot.event_store.find_mission_by_id(mission_id)
    if mission is None or mission.user_id != interaction.user.id:
        await interaction.response.send_message(
            "Chỉ thành viên nhận nhiệm vụ này mới có thể bổ sung bằng chứng.",
            ephemeral=True,
        )
        return
    if mission.status != "rejected":
        await interaction.response.send_message(
            "Đơn nhiệm vụ này không còn ở trạng thái cần bổ sung nữa.",
            ephemeral=True,
        )
        return
    bot._event_supplement_targets[interaction.user.id] = mission_id
    await interaction.response.send_message(
        f"### 📎 Đã chọn đơn `{mission_id}` để bổ sung bằng chứng\n"
        "> Dùng lệnh `/nopanh` để nộp thêm ảnh *(chỉ mình bạn thấy)*.\n"
        "> Sau khi nộp đủ ảnh, bấm **`✅ XÁC NHẬN DONE`** để gửi duyệt lại!\n"
        "-# Tối đa 10 ảnh/lần · Có thể dùng `/nopanh` nhiều lần liên tiếp trước khi bấm DONE.",
        ephemeral=True,
    )


async def _handle_rejected_cancel_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    """Ask for confirmation before cancelling a rejected mission."""
    mission = bot.event_store.find_mission_by_id(mission_id)
    if mission is None or mission.user_id != interaction.user.id:
        await interaction.response.send_message(
            "Chỉ thành viên nhận nhiệm vụ này mới có thể hủy.", ephemeral=True
        )
        return
    if mission.status == "pending_review":
        await interaction.response.send_message(
            "⚠️ Đơn nhiệm vụ này đã được xác nhận **DONE** và đang chờ quản lí duyệt — không thể hủy bằng nút này nữa!",
            ephemeral=True,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.", ephemeral=True
        )
        return

    await interaction.response.send_message(
        "### ⚠️ Xác nhận hủy nhiệm vụ\n"
        "> Bạn chắc chắn là muốn **hủy nhiệm vụ này** và đợi **5 phút** để nhận nhiệm vụ mới không?\n"
        "-# Bấm **XÁC NHẬN** để hủy nhiệm vụ, hoặc bấm **HỦY** để giữ lại nhiệm vụ hiện tại.",
        view=ConfirmCancelMissionView(bot, mission_id, from_rejected=True),
        ephemeral=True,
    )


async def _execute_rejected_cancel_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    mission = bot.event_store.find_mission_by_id(mission_id)
    if mission is None or mission.user_id != interaction.user.id:
        await interaction.response.edit_message(
            content="Nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", view=None
        )
        return
    if mission.status == "pending_review":
        await interaction.response.edit_message(
            content="⚠️ Đơn nhiệm vụ này đã được xác nhận **DONE** và đang chờ quản lí duyệt — không thể hủy bằng nút này nữa!",
            view=None,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.", ephemeral=True
        )
        return

    bot._event_processing_missions.add(mission_id)
    try:
        await interaction.response.defer(ephemeral=True)
        cancelled = await bot.event_store.cancel_mission(
            interaction.user.id, mission_id=mission_id
        )
        if cancelled is None:
            await interaction.edit_original_response(
                content="Nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", view=None
            )
            return

        await _update_log_message(bot, cancelled, "Đã hủy", view=None)
        await _send_public_event_notice(
            bot,
            cancelled,
            status_label="Hủy nhiệm vụ",
            actor_name=str(interaction.user),
        )
        await interaction.edit_original_response(
            content=(
                "### ❌ Đã hủy nhiệm vụ\n"
                "> Bạn đã hủy nhiệm vụ thành công. Vui lòng đợi **5 phút** trước khi nhận nhiệm vụ mới."
            ),
            view=None,
        )
    finally:
        bot._event_processing_missions.discard(mission_id)


async def _handle_approve_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    if not bot.is_event_manager(interaction.user):
        await interaction.response.send_message(
            "Chỉ Role **Manager Department** hoặc **Người quản lí** mới có thể duyệt nhiệm vụ.",
            ephemeral=True,
        )
        return

    mission = bot.event_store.find_mission_by_id(mission_id)
    if mission is None:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
        )
        return
    if mission.status != "pending_review":
        await interaction.response.send_message(
            "Đơn nhiệm vụ này hiện không ở trạng thái **Đang chờ duyệt**.",
            ephemeral=True,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được quản lí khác xử lý, vui lòng chờ giây lát.",
            ephemeral=True,
        )
        return

    bot._event_processing_missions.add(mission_id)
    try:
        await interaction.response.defer(ephemeral=True)
        result = await bot.event_store.approve_mission(mission_id)
        if result is None:
            await interaction.followup.send(
                "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
            )
            return

        approved_mission, _player = result
        await _update_log_message(bot, approved_mission, "Được Duyệt", view=None)
        await _send_public_event_notice(
            bot,
            approved_mission,
            status_label="Được Duyệt",
            actor_name=str(interaction.user),
        )
        await interaction.followup.send(
            f"### ✅ Đã duyệt nhiệm vụ\n"
            f"> **Thành viên:** `{approved_mission.character_name}` · **Điểm cộng:** **`+{approved_mission.points:g}`** điểm thi đua.",
            ephemeral=True,
        )
    finally:
        bot._event_processing_missions.discard(mission_id)


async def _handle_reject_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    if not bot.is_event_manager(interaction.user):
        await interaction.response.send_message(
            "Chỉ Role **Manager Department** hoặc **Người quản lí** mới có thể tương tác nút này.",
            ephemeral=True,
        )
        return

    mission = bot.event_store.find_mission_by_id(mission_id)
    if mission is None:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
        )
        return
    if mission.status != "pending_review":
        await interaction.response.send_message(
            "Đơn nhiệm vụ này hiện không ở trạng thái **Đang chờ duyệt**.",
            ephemeral=True,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.",
            ephemeral=True,
        )
        return

    await interaction.response.send_modal(RejectReasonModal(bot, mission_id))


async def _handle_manager_cancel_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    if not bot.is_event_manager(interaction.user):
        await interaction.response.send_message(
            "Chỉ Role **Manager Department** hoặc **Người quản lí** mới có thể tương tác nút này.",
            ephemeral=True,
        )
        return

    mission = bot.event_store.find_mission_by_id(mission_id)
    if mission is None:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
        )
        return
    if mission.status != "pending_review":
        await interaction.response.send_message(
            "Đơn nhiệm vụ này hiện không ở trạng thái **Đang chờ duyệt**.",
            ephemeral=True,
        )
        return
    if mission_id in bot._event_processing_missions:
        await interaction.response.send_message(
            "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.",
            ephemeral=True,
        )
        return

    await interaction.response.send_modal(ManagerCancelReasonModal(bot, mission_id))


async def _handle_inspect_mission(
    bot: "DiscordGeminiBot",
    mission_id: str,
    interaction: discord.Interaction,
) -> None:
    """Display full tasks and all uploaded proof images for one of today's missions."""
    from datetime import datetime as _dt

    item = bot.event_store.find_today_mission_for_view(interaction.user.id, mission_id)
    if item is None:
        await interaction.response.send_message(
            "### ℹ️ Không tìm thấy đơn nhiệm vụ\n"
            "> Đơn này không tồn tại, không thuộc về bạn hoặc đã qua ngày mới nên danh sách hôm qua đã được xóa tự động.",
            ephemeral=True,
        )
        return

    tier_info = TIER_INFO.get(item["tier"], {"label": "NHIỆM VỤ", "short": "NV"})
    status_text = MISSION_STATUS_LABELS.get(item["status"], item["status"])
    pts_str = format_points(float(item["points"]))
    proof_urls: list[str] = list(item.get("proof_urls") or [])
    task_lines = "\n".join(f"- {t}" for t in (item.get("tasks") or [])) or "- *(Không có mô tả)*"

    try:
        dt_str = _dt.fromisoformat(item["created_at_iso"]).astimezone(VN_TZ).strftime("%H:%M · %d/%m/%Y")
    except (ValueError, KeyError):
        dt_str = "Hôm nay"

    lines = [
        f"## 🔍 CHI TIẾT ĐƠN `{item['mission_id']}` — {tier_info['label']}",
        f"> **Thành viên:** `{item['character_name']}`",
        f"> **Trạng thái:** **{status_text}**",
        f"> **Điểm thưởng:** **`+{pts_str} điểm`** · **Thời gian:** `{dt_str}`",
        f"> **Ảnh bằng chứng đã nộp:** **{len(proof_urls)} ảnh**",
    ]
    if item.get("reason"):
        lines.append(f"> **Lý do:** {item['reason']}")
    lines.append("")
    lines.append("### 📋 Nội dung nhiệm vụ")
    lines.append(task_lines)
    if not proof_urls:
        lines.append("\n-# Bạn chưa nộp ảnh bằng chứng nào cho đơn này — dùng lệnh `/nopanh` để nộp ảnh.")

    pages = _build_proof_embed_pages(proof_urls)
    first_embeds = pages[0] if pages else []
    await interaction.response.send_message(
        content="\n".join(lines),
        embeds=first_embeds,
        ephemeral=True,
    )
    for page_idx, extra_embeds in enumerate(pages[1:], 2):
        start_num = (page_idx - 1) * MAX_EMBEDS_PER_MESSAGE + 1
        end_num = start_num + len(extra_embeds) - 1
        await interaction.followup.send(
            content=f"### 📎 Ảnh bằng chứng đơn `{item['mission_id']}` (`#{start_num}`–`#{end_num}` / `{len(proof_urls)}` ảnh)",
            embeds=extra_embeds,
            ephemeral=True,
        )


class DynamicEventButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"ev_(?P<action>approve|reject|mgrcancel|supp|rejcancel|rejcancelok|confirm|done|cancel|cancelok|cancelno|inspect):(?P<mission_id>[a-f0-9]+)",
):
    """Single-dispatch persistent button item for all mission interactions."""

    def __init__(
        self,
        action: str,
        mission_id: str,
        *,
        label: str | None = None,
        emoji: str | None = None,
        style: discord.ButtonStyle = discord.ButtonStyle.secondary,
    ) -> None:
        super().__init__(
            discord.ui.Button(
                label=label or action,
                emoji=emoji,
                style=style,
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
            await _handle_approve_mission(bot, self.mission_id, interaction)
        elif self.action == "reject":
            await _handle_reject_mission(bot, self.mission_id, interaction)
        elif self.action == "mgrcancel":
            await _handle_manager_cancel_mission(bot, self.mission_id, interaction)
        elif self.action == "supp":
            await _handle_supplement_mission(bot, self.mission_id, interaction)
        elif self.action == "rejcancel":
            await _handle_rejected_cancel_mission(bot, self.mission_id, interaction)
        elif self.action == "rejcancelok":
            await _execute_rejected_cancel_mission(bot, self.mission_id, interaction)
        elif self.action == "confirm":
            await _handle_confirm_mission(bot, self.mission_id, interaction)
        elif self.action == "done":
            await _handle_done_mission(bot, self.mission_id, interaction)
        elif self.action == "cancel":
            await _handle_cancel_mission(bot, self.mission_id, interaction)
        elif self.action == "cancelok":
            await _execute_cancel_mission(bot, self.mission_id, interaction)
        elif self.action == "cancelno":
            await _handle_abort_cancel(bot, self.mission_id, interaction)
        elif self.action == "inspect":
            await _handle_inspect_mission(bot, self.mission_id, interaction)


class MissionInspectSelect(discord.ui.Select):
    """Dropdown selector when a member has > 5 missions today in /xemnhiemvu."""

    def __init__(self, bot: "DiscordGeminiBot", missions: list[dict]) -> None:
        self.bot = bot
        options: list[discord.SelectOption] = []
        for idx, item in enumerate(missions[:25], 1):
            tier_short = TIER_INFO.get(item["tier"], {}).get("short", "NV")
            status_text = MISSION_STATUS_LABELS.get(item["status"], item["status"])
            proof_cnt = len(item.get("proof_urls") or [])
            options.append(
                discord.SelectOption(
                    label=f"#{idx} · {tier_short} ({item['mission_id']})"[:100],
                    description=f"{status_text} · {proof_cnt} ảnh đã nộp"[:100],
                    value=item["mission_id"],
                )
            )
        super().__init__(
            placeholder="Chọn đơn nhiệm vụ để xem chi tiết & ảnh đã nộp...",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        await _handle_inspect_mission(self.bot, self.values[0], interaction)


class MissionInspectView(discord.ui.View):
    """Interactive buttons (<=5) or dropdown (>5) under /xemnhiemvu to inspect each mission."""

    def __init__(self, bot: "DiscordGeminiBot", missions: list[dict]) -> None:
        super().__init__(timeout=300 if len(missions) > 5 else None)
        self.bot = bot
        if len(missions) <= 5:
            for idx, item in enumerate(missions, 1):
                tier_short = TIER_INFO.get(item["tier"], {}).get("short", "NV")
                proof_cnt = len(item.get("proof_urls") or [])
                self.add_item(
                    DynamicEventButton(
                        "inspect",
                        item["mission_id"],
                        label=f"#{idx} {tier_short} ({proof_cnt} ảnh)",
                        emoji="🔍",
                        style=discord.ButtonStyle.primary,
                    )
                )
        else:
            self.add_item(MissionInspectSelect(bot, missions))


class ConfirmCancelMissionView(discord.ui.View):
    """2-step confirmation buttons (XÁC NHẬN / HỦY) before cancelling a mission."""

    def __init__(
        self,
        bot: "DiscordGeminiBot",
        mission_id: str,
        *,
        from_rejected: bool = False,
    ) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.mission_id = mission_id

        ok_action = "rejcancelok" if from_rejected else "cancelok"
        self.add_item(
            DynamicEventButton(
                ok_action,
                mission_id,
                label="XÁC NHẬN",
                emoji="✅",
                style=discord.ButtonStyle.danger,
            )
        )
        self.add_item(
            DynamicEventButton(
                "cancelno",
                mission_id,
                label="HỦY",
                emoji="❌",
                style=discord.ButtonStyle.secondary,
            )
        )


class MissionDecisionView(discord.ui.View):
    """Ephemeral Confirm / Done / Cancel buttons attached to a mission card."""

    def __init__(
        self,
        bot: "DiscordGeminiBot",
        mission_id: str,
        *,
        confirmed: bool = False,
        allow_cancel: bool = True,
    ) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.mission_id = mission_id

        if not confirmed:
            self.add_item(
                DynamicEventButton(
                    "confirm",
                    mission_id,
                    label="XÁC NHẬN",
                    emoji="✅",
                    style=discord.ButtonStyle.success,
                )
            )
        else:
            self.add_item(
                DynamicEventButton(
                    "done",
                    mission_id,
                    label="XÁC NHẬN DONE",
                    emoji="✅",
                    style=discord.ButtonStyle.success,
                )
            )

        if allow_cancel:
            self.add_item(
                DynamicEventButton(
                    "cancel",
                    mission_id,
                    label="HỦY NHIỆM VỤ",
                    emoji="❌",
                    style=discord.ButtonStyle.danger,
                )
            )


class RejectedActionView(discord.ui.View):
    """Buttons on a rejected notice allowing the player to supplement proof or cancel."""

    def __init__(self, bot: "DiscordGeminiBot", mission_id: str) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.mission_id = mission_id

        self.add_item(
            DynamicEventButton(
                "supp",
                mission_id,
                label="Bổ sung bằng chứng",
                emoji="📎",
                style=discord.ButtonStyle.primary,
            )
        )
        self.add_item(
            DynamicEventButton(
                "rejcancel",
                mission_id,
                label="Hủy nhiệm vụ",
                emoji="❌",
                style=discord.ButtonStyle.danger,
            )
        )


class ReviewMissionView(discord.ui.View):
    """Manager-only Approve / Reject+Supplement / Cancel buttons in #log-ai."""

    def __init__(self, bot: "DiscordGeminiBot", mission_id: str) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        self.mission_id = mission_id

        self.add_item(
            DynamicEventButton(
                "approve",
                mission_id,
                label="DUYỆT",
                emoji="✅",
                style=discord.ButtonStyle.success,
            )
        )
        self.add_item(
            DynamicEventButton(
                "reject",
                mission_id,
                label="KHÔNG DUYỆT / BỔ SUNG",
                emoji="📝",
                style=discord.ButtonStyle.primary,
            )
        )
        self.add_item(
            DynamicEventButton(
                "mgrcancel",
                mission_id,
                label="HỦY NHIỆM VỤ",
                emoji="❌",
                style=discord.ButtonStyle.danger,
            )
        )


async def _roll_and_send_mission(
    bot: "DiscordGeminiBot",
    interaction: discord.Interaction,
    tier: str,
    character_name: str,
) -> None:
    """Roll a new mission with spin effect, remember the user's character name, and show the card."""
    store = bot.event_store
    user_id = interaction.user.id
    canonical_name = store._canonicalize_with_roster(character_name)

    bot._event_rolling_users.add(user_id)
    try:
        tier_short = TIER_INFO[tier]["short"]
        await interaction.response.send_message(
            "### 🎲 Đang quay ngẫu nhiên nhiệm vụ...\n"
            f"> **Thành viên:** `{canonical_name}` · **Cấp độ:** **{tier_short}**\n"
            "-# Vui lòng chờ trong giây lát...",
            ephemeral=True,
        )
        await asyncio.sleep(2.5)

        if store.get_working_mission(user_id) is not None or store.get_cooldown_remaining(user_id) > 0:
            await interaction.edit_original_response(
                content=(
                    "### ⚠️ Không thể nhận nhiệm vụ\n"
                    "> Bạn đang có nhiệm vụ chưa bấm DONE hoặc đang trong thời gian chờ **5 phút** sau khi hủy."
                ),
                view=None,
            )
            return

        # Persist user -> character_name binding together with mission creation (single Gist save)
        store.user_characters[str(user_id)] = canonical_name
        mission = await store.create_mission(
            user_id=user_id,
            discord_name=str(interaction.user),
            character_name=canonical_name,
            tier=tier,
        )
        points = store.get_player_points(canonical_name)
        card = format_mission_card(mission, points, confirmed=False)
        view = MissionDecisionView(bot, mission.mission_id, confirmed=False)
        await interaction.edit_original_response(content=card, view=view)
    finally:
        bot._event_rolling_users.discard(user_id)


class CharacterNameModal(discord.ui.Modal, title="Nhập tên nhân vật (chỉ cần 1 lần đầu)"):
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
        user_id = interaction.user.id

        if not store.is_event_open():
            await interaction.response.send_message(
                "### 🔒 Sự kiện hiện đang đóng\n"
                "> Sự kiện hiện đã kết thúc hoặc chưa được mở.",
                ephemeral=True,
            )
            return

        if user_id in self.bot._event_rolling_users:
            await interaction.response.send_message(
                "### ⏳ Đang xử lý\n"
                "> Hệ thống đang quay nhiệm vụ cho bạn, vui lòng đợi trong giây lát.",
                ephemeral=True,
            )
            return

        if store.get_working_mission(user_id) is not None:
            await interaction.response.send_message(
                "### ⚠️ Bạn đang có nhiệm vụ chưa xác nhận DONE\n"
                "> Mỗi thành viên chỉ được làm **1 nhiệm vụ** tại một thời điểm.\n"
                "-# Hãy nộp ảnh bằng `/nopanh` rồi bấm **XÁC NHẬN DONE** (để nhận ngay nhiệm vụ mới) hoặc bấm **HỦY BỎ**.",
                ephemeral=True,
            )
            return

        cd = store.get_cooldown_remaining(user_id)
        if cd > 0:
            await interaction.response.send_message(
                "### ⏳ Đang trong thời gian chờ\n"
                f"> Bạn vừa hủy nhiệm vụ gần đây. Vui lòng đợi thêm **`{_format_cooldown(cd)}`** trước khi nhận nhiệm vụ mới.",
                ephemeral=True,
            )
            return

        name = self.character_name.value.strip()
        if "_" not in name or " " in name:
            await interaction.response.send_message(
                "### ⚠️ Sai định dạng tên nhân vật\n"
                "> Vui lòng nhập đúng tên nhân vật **có dấu `_`** và không chứa khoảng trắng *(ví dụ: `Vo_Tien`)*.",
                ephemeral=True,
            )
            return

        await _roll_and_send_mission(self.bot, interaction, self.tier, name)


class RejectReasonModal(discord.ui.Modal, title="Không duyệt / Yêu cầu bổ sung"):
    """Modal for a manager to enter the rejection/supplement reason."""

    reason = discord.ui.TextInput(
        label="Lý do không duyệt / cần bổ sung",
        placeholder="Ví dụ: Ảnh mờ, thiếu ngày/giờ hoặc còn thiếu ảnh chứng minh...",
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
        if self.mission_id in self.bot._event_processing_missions:
            await interaction.response.send_message(
                "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.", ephemeral=True
            )
            return

        self.bot._event_processing_missions.add(self.mission_id)
        try:
            await interaction.response.defer(ephemeral=True)
            mission = await store.reject_mission(self.mission_id, self.reason.value)
            if mission is None:
                await interaction.followup.send(
                    "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
                )
                return

            await _update_log_message(self.bot, mission, "Không duyệt / Bổ sung", view=None)
            await _send_public_event_notice(
                self.bot,
                mission,
                status_label="Không duyệt / Bổ sung",
                actor_name=str(interaction.user),
                reason=mission.reject_reason,
                view=RejectedActionView(self.bot, mission.mission_id),
            )
            await interaction.followup.send(
                f"### 📝 Đã yêu cầu bổ sung\n"
                f"> **Thành viên:** `{mission.character_name}`\n"
                f"> **Lý do:** {mission.reject_reason}",
                ephemeral=True,
            )
        finally:
            self.bot._event_processing_missions.discard(self.mission_id)


class ManagerCancelReasonModal(discord.ui.Modal, title="Hủy nhiệm vụ của người chơi"):
    """Modal for a manager to enter a reason and permanently cancel a pending mission."""

    reason = discord.ui.TextInput(
        label="Lý do hủy nhiệm vụ",
        placeholder="Ví dụ: Gian lận ảnh, ảnh cũ từ ngày trước hoặc không hợp lệ...",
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
        if self.mission_id in self.bot._event_processing_missions:
            await interaction.response.send_message(
                "Đơn nhiệm vụ này đang được xử lý, vui lòng chờ giây lát.", ephemeral=True
            )
            return

        self.bot._event_processing_missions.add(self.mission_id)
        try:
            await interaction.response.defer(ephemeral=True)
            mission = await store.manager_cancel_mission(self.mission_id, self.reason.value)
            if mission is None:
                await interaction.followup.send(
                    "Đơn nhiệm vụ này đã được xử lý hoặc bị hủy trước đó.", ephemeral=True
                )
                return

            await _update_log_message(self.bot, mission, "Hủy nhiệm vụ", view=None)
            await _send_public_event_notice(
                self.bot,
                mission,
                status_label="Hủy nhiệm vụ",
                actor_name=str(interaction.user),
                reason=mission.reject_reason,
                view=None,
            )
            await interaction.followup.send(
                f"### ❌ Đã hủy nhiệm vụ của thành viên\n"
                f"> **Thành viên:** `{mission.character_name}`\n"
                f"> **Lý do:** {mission.reject_reason}",
                ephemeral=True,
            )
        finally:
            self.bot._event_processing_missions.discard(self.mission_id)


class EventPanelView(discord.ui.View):
    """Persistent 1 / 2 / 3 buttons attached to the event opening message."""

    def __init__(self, bot: "DiscordGeminiBot") -> None:
        super().__init__(timeout=None)
        self.bot = bot

    async def _open_modal(self, interaction: discord.Interaction, tier: str) -> None:
        store = self.bot.event_store
        user_id = interaction.user.id

        if not store.is_event_open():
            await interaction.response.send_message(
                "### 🔒 Sự kiện hiện đang đóng\n"
                "> Sự kiện hiện đã kết thúc hoặc chưa được mở.",
                ephemeral=True,
            )
            return

        if user_id in self.bot._event_rolling_users:
            await interaction.response.send_message(
                "### ⏳ Đang xử lý\n"
                "> Hệ thống đang quay nhiệm vụ cho bạn, vui lòng đợi trong giây lát.",
                ephemeral=True,
            )
            return

        existing = store.get_working_mission(user_id)
        if existing is not None:
            points = store.get_player_points(existing.character_name)
            if existing.status == "offered":
                card = format_mission_card(existing, points, confirmed=False)
                await interaction.response.send_message(
                    f"> ⚠️ Bạn đang có **1 nhiệm vụ chưa xác nhận**. Hãy bấm **XÁC NHẬN** hoặc **HỦY BỎ** *(chờ 5 phút)* trước khi nhận nhiệm vụ mới.\n\n{card}",
                    view=MissionDecisionView(self.bot, existing.mission_id, confirmed=False),
                    ephemeral=True,
                )
            else:
                card = format_mission_card(existing, points, confirmed=True)
                proof_note = (
                    f"đã nộp **{len(existing.proof_urls)} ảnh** — bấm **`✅ XÁC NHẬN DONE`** bên dưới để gửi duyệt và nhận ngay nhiệm vụ mới!"
                    if existing.proof_urls
                    else "chưa nộp ảnh — hãy dùng `/nopanh` gửi ảnh rồi bấm **`✅ XÁC NHẬN DONE`** để mở khóa nhận nhiệm vụ mới!"
                )
                await interaction.response.send_message(
                    f"> ⚠️ Bạn đang có **1 nhiệm vụ đang làm** ({proof_note})\n\n{card}",
                    view=MissionDecisionView(self.bot, existing.mission_id, confirmed=True),
                    ephemeral=True,
                )
            return

        cd = store.get_cooldown_remaining(user_id)
        if cd > 0:
            await interaction.response.send_message(
                "### ⏳ Đang trong thời gian chờ\n"
                f"> Bạn vừa hủy nhiệm vụ gần đây. Vui lòng đợi thêm **`{_format_cooldown(cd)}`** trước khi nhận nhiệm vụ mới.",
                ephemeral=True,
            )
            return

        known_name = store.get_user_character_name(user_id)
        if not known_name:
            display = getattr(interaction.user, "display_name", "") or ""
            uname = getattr(interaction.user, "name", "") or ""
            known_name = store.match_roster_name(display, uname)

        if known_name:
            await _roll_and_send_mission(self.bot, interaction, tier, known_name)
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
