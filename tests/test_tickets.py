"""Unit tests for the `/tickets` private room & voice interview mic system."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import discord
import pytest

from src.bot import DiscordGeminiBot
from src.config import BotConfig
from src.ticket_manager import (
    TICKET_CREATE_COOLDOWN_SECONDS,
    TICKET_IDLE_DELETE_SECONDS,
    TICKET_TYPES,
    ConfirmCancelTicketView,
    TicketPanelView,
    TicketRoomControlView,
    build_private_ticket_overwrites,
    build_private_voice_overwrites,
    build_ticket_channel_topic,
    extract_ticket_created_timestamp,
    extract_ticket_owner_id,
    format_cooldown_remaining,
    format_ticket_channel_name,
    format_ticket_menu_text,
    has_required_ticket_role,
    is_ticket_channel,
    is_voice_ticket_channel,
)


def _make_config(tmp_path) -> BotConfig:
    return BotConfig(
        discord_token="test-token",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Base",
        guild_id=None,
        port=8080,
        knowledge_file=tmp_path / "knowledge.json",
        skill_file=tmp_path / "skills.json",
        command_file=tmp_path / "commands.json",
        event_file=tmp_path / "events.json",
        api_usage_file=tmp_path / "api_usage.json",
    )


class _FakeRole:
    def __init__(self, role_id: int, name: str, *, is_default: bool = False, admin: bool = False) -> None:
        self.id = role_id
        self.name = name
        self._is_default = is_default
        self.permissions = SimpleNamespace(administrator=admin, manage_guild=False)

    def is_default(self) -> bool:
        return self._is_default


class _FakeMember:
    def __init__(
        self,
        user_id: int,
        name: str,
        *,
        display_name: str | None = None,
        roles: list[Any] | None = None,
        admin: bool = False,
        bot: bool = False,
    ) -> None:
        self.id = user_id
        self.name = name
        self.display_name = display_name or name
        self.mention = f"<@{user_id}>"
        self.roles = roles or []
        self.guild_permissions = SimpleNamespace(administrator=admin)
        self.bot = bot


def _make_role(role_id: int, name: str, *, is_default: bool = False, admin: bool = False) -> _FakeRole:
    return _FakeRole(role_id, name, is_default=is_default, admin=admin)


def test_ticket_menu_text_and_naming_and_roles() -> None:
    text = format_ticket_menu_text()
    assert "MENU TẠO PHÒNG" in text
    assert "1. Tạo mic phỏng vấn." in text
    assert "2. Tạo phòng thi." in text
    assert "3. Tạo phòng khiếu nại riêng." in text

    assert format_ticket_channel_name("Tran_Nguyen_Khoi", "phong_van") == "Phỏng vấn Tran_Nguyen_Khoi"
    assert format_ticket_channel_name("Nguyễn Văn A", "thi") == "nguyen-van-a-phong-thi"
    assert format_ticket_channel_name("Hatsune_Miku", "khieu_nai") == "hatsune-miku-khieu-nai-rieng"

    phobien_user = _FakeMember(1, "PB", roles=[_make_role(10, "Phổ biến - STAFF")])
    member_user = _FakeMember(2, "Mem", roles=[_make_role(1, "Member")])
    helper_user = _FakeMember(3, "Help", roles=[_make_role(2, "Helper - STAFF")])
    no_role_user = _FakeMember(4, "None", roles=[])

    assert has_required_ticket_role(phobien_user, "phổ biến - staff") is True
    assert has_required_ticket_role(member_user, "phổ biến - staff") is False
    assert has_required_ticket_role(member_user, "member") is True
    assert has_required_ticket_role(member_user, "helper") is False
    assert has_required_ticket_role(helper_user, "helper") is True
    assert has_required_ticket_role(no_role_user, "member") is False
    assert format_cooldown_remaining(275) == "4 phút 35 giây"
    assert format_cooldown_remaining(45) == "45 giây"


def test_private_text_and_voice_overwrites_restrict_to_creator_and_managers() -> None:
    default_role = _make_role(0, "@everyone", is_default=True)
    member_role = _make_role(1, "Member")
    phobien_role = _make_role(2, "Phổ biến - STAFF")
    md_role = _make_role(3, "Manager Department")
    ql_role = _make_role(4, "Người quản lí")
    creator = _FakeMember(555, "Player_One")
    bot_me = _FakeMember(999, "Bot")
    guild = SimpleNamespace(
        default_role=default_role,
        me=bot_me,
        roles=[default_role, member_role, phobien_role, md_role, ql_role],
    )

    text_ow = build_private_ticket_overwrites(guild, creator)  # type: ignore[arg-type]
    assert text_ow[default_role].view_channel is False
    assert text_ow[creator].view_channel is True
    assert text_ow[md_role].view_channel is True
    assert text_ow[ql_role].view_channel is True
    assert member_role not in text_ow

    voice_ow = build_private_voice_overwrites(guild, creator)  # type: ignore[arg-type]
    assert voice_ow[default_role].view_channel is False
    assert voice_ow[default_role].connect is False
    assert voice_ow[creator].view_channel is True
    assert voice_ow[creator].connect is True
    assert voice_ow[creator].speak is True
    assert voice_ow[creator].send_messages is True
    assert voice_ow[md_role].connect is True
    assert voice_ow[ql_role].connect is True
    assert phobien_role not in voice_ow
    assert member_role not in voice_ow


@pytest.mark.asyncio
async def test_create_voice_interview_mic_enforces_phobien_role_and_5min_cooldown(tmp_path) -> None:
    bot = DiscordGeminiBot(_make_config(tmp_path))
    bot._register_commands()
    assert "tickets" in {cmd.name for cmd in bot.tree.get_commands()}

    # 1. Member user without "Phổ biến - STAFF" cannot open Mic phỏng vấn
    member_role = _make_role(1, "Member")
    member_user = _FakeMember(1001, "MemberUser", display_name="Member_One", roles=[member_role])
    resp_denied = SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock())
    inter_denied = SimpleNamespace(
        user=member_user,
        guild=SimpleNamespace(),
        channel=SimpleNamespace(),
        response=resp_denied,
        followup=SimpleNamespace(send=AsyncMock()),
    )
    await bot.ticket_manager.create_ticket_room(inter_denied, "phong_van")  # type: ignore[arg-type]
    resp_denied.send_message.assert_awaited_once()
    assert "Phổ biến - STAFF" in resp_denied.send_message.call_args.args[0]

    # 2. User WITH "Phổ biến - STAFF" creates a private VoiceChannel named "Phỏng vấn <creator>" in Khu Vực Phỏng Vấn
    phobien_role = _make_role(10, "Phổ biến - STAFF")
    helper_role = _make_role(11, "Helper - STAFF")
    candidate = _FakeMember(
        1002, "PBUser", display_name="Tran_Nguyen_Khoi", roles=[phobien_role, member_role]
    )
    created_vc = SimpleNamespace(
        id=777002,
        name="Phỏng vấn Tran_Nguyen_Khoi",
        type=discord.ChannelType.voice,
        category_id=bot.config.ticket_interview_category_id,
        mention="<#777002>",
        send=AsyncMock(),
        delete=AsyncMock(),
    )
    created_text = SimpleNamespace(
        id=777003,
        mention="<#777003>",
        send=AsyncMock(),
        delete=AsyncMock(),
    )
    cat_interview = SimpleNamespace(
        id=bot.config.ticket_interview_category_id, name="📩 𝗞𝗵𝘂 𝗩𝘂̛̣𝗰 𝗣𝗵𝗼̉𝗻𝗴 𝗩𝗮̂́𝗻"
    )
    cat_exam = SimpleNamespace(id=bot.config.exam_category_id, name="PHÒNG MÔ PHỔNG")
    cat_member = SimpleNamespace(
        id=bot.config.ticket_complaint_category_id, name="🌐 𝗠𝗲𝗺𝗯𝗲𝗿 | 𝗚𝗧𝗔-𝗔𝗘.𝗖𝗢𝗠"
    )
    default_role = _make_role(0, "@everyone", is_default=True)
    md_role = _make_role(3, "Manager Department")
    guild = SimpleNamespace(
        default_role=default_role,
        me=_FakeMember(999, "Bot"),
        roles=[default_role, member_role, helper_role, phobien_role, md_role],
        categories=[cat_interview, cat_exam, cat_member],
        create_voice_channel=AsyncMock(return_value=created_vc),
        create_text_channel=AsyncMock(return_value=created_text),
    )
    resp_ok = SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock())
    followup_ok = SimpleNamespace(send=AsyncMock())
    inter_ok = SimpleNamespace(
        user=candidate,
        guild=guild,
        channel=SimpleNamespace(category=None),
        response=resp_ok,
        followup=followup_ok,
    )
    await bot.ticket_manager.create_ticket_room(inter_ok, "phong_van")  # type: ignore[arg-type]

    guild.create_voice_channel.assert_awaited_once()
    guild.create_text_channel.assert_not_awaited()
    call_kwargs = guild.create_voice_channel.call_args.kwargs
    assert call_kwargs["name"] == "Phỏng vấn Tran_Nguyen_Khoi"
    assert call_kwargs["category"] is cat_interview
    assert call_kwargs["overwrites"][default_role].connect is False
    assert call_kwargs["overwrites"][candidate].connect is True
    assert call_kwargs["overwrites"][md_role].connect is True

    # Verify Phòng thi goes into PHÒNG MÔ PHỔNG and Phòng khiếu nại riêng goes into Member category
    helper_user = _FakeMember(1003, "HelperUser", display_name="Helper_One", roles=[helper_role])
    await bot.ticket_manager.create_ticket_room(
        SimpleNamespace(
            user=helper_user,
            guild=guild,
            channel=SimpleNamespace(category=None),
            response=SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock()),
            followup=SimpleNamespace(send=AsyncMock()),
        ),  # type: ignore[arg-type]
        "thi",
    )
    assert guild.create_text_channel.call_args.kwargs["category"] is cat_exam

    complaint_user = _FakeMember(1004, "CompUser", display_name="Member_Two", roles=[member_role])
    await bot.ticket_manager.create_ticket_room(
        SimpleNamespace(
            user=complaint_user,
            guild=guild,
            channel=SimpleNamespace(category=None),
            response=SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock()),
            followup=SimpleNamespace(send=AsyncMock()),
        ),  # type: ignore[arg-type]
        "khieu_nai",
    )
    assert guild.create_text_channel.call_args.kwargs["category"] is cat_member

    # Welcome message with cancel button posted into voice channel's built-in text chat
    created_vc.send.assert_awaited_once()
    assert isinstance(created_vc.send.call_args.kwargs["view"], TicketRoomControlView)
    welcome_embed = created_vc.send.call_args.kwargs["embed"]
    assert "(ID: 1002)" in (welcome_embed.footer.text or "")

    for t in list(bot.ticket_manager._idle_tasks.values()):
        t.cancel()

    # 3. Trying to create another room immediately hits 5-minute cooldown
    resp_cd = SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock())
    inter_cd = SimpleNamespace(
        user=candidate,
        guild=guild,
        channel=SimpleNamespace(category=None),
        response=resp_cd,
        followup=SimpleNamespace(send=AsyncMock()),
    )
    await bot.ticket_manager.create_ticket_room(inter_cd, "khieu_nai")  # type: ignore[arg-type]
    resp_cd.send_message.assert_awaited_once()
    assert "Vui lòng đợi" in resp_cd.send_message.call_args.args[0]
    assert bot.ticket_manager.remaining_cooldown(1002) > 0
    assert (
        bot.ticket_manager.remaining_cooldown(
            1002, now=time.time() + TICKET_CREATE_COOLDOWN_SECONDS + 1
        )
        == 0
    )


@pytest.mark.asyncio
async def test_cancel_button_works_in_both_text_and_voice_chat_with_confirmation(tmp_path) -> None:
    bot = DiscordGeminiBot(_make_config(tmp_path))

    # Restart-safe voice mic channel in Khu Vực Phỏng Vấn (no in-memory meta, owner parsed from control embed footer)
    vc_channel = SimpleNamespace(
        id=888002,
        name="Phỏng vấn Member_One",
        type=discord.ChannelType.voice,
        category_id=bot.config.ticket_interview_category_id,
        category=SimpleNamespace(
            id=bot.config.ticket_interview_category_id, name="📩 𝗞𝗵𝘂 𝗩𝘂̛̣𝗰 𝗣𝗵𝗼̉𝗻𝗴 𝗩𝗮̂́𝗻"
        ),
        delete=AsyncMock(),
    )
    control_msg = SimpleNamespace(
        embeds=[
            discord.Embed(title="MIC PHỎNG VẤN").set_footer(
                text="Người tạo: Member_One (ID: 1001) • Tự động xóa sau 15 phút"
            )
        ]
    )
    assert (
        is_voice_ticket_channel(
            vc_channel, allowed_category_ids=(bot.config.ticket_interview_category_id,)
        )
        is True
    )
    assert (
        is_ticket_channel(
            vc_channel, allowed_category_ids=(bot.config.ticket_interview_category_id,)
        )
        is True
    )
    assert extract_ticket_owner_id(vc_channel, message=control_msg) == 1001

    # Outsider cannot cancel
    outsider = _FakeMember(2002, "Outsider")
    resp_out = SimpleNamespace(send_message=AsyncMock())
    view = TicketRoomControlView(bot)
    await view.btn_request_cancel.callback(
        SimpleNamespace(user=outsider, channel=vc_channel, message=control_msg, response=resp_out)  # type: ignore[arg-type]
    )
    assert "Chỉ người tạo phòng" in resp_out.send_message.call_args.args[0]
    vc_channel.delete.assert_not_awaited()

    # Owner clicks Huỷ phòng -> gets confirmation prompt, channel NOT deleted yet
    owner = _FakeMember(1001, "Member_One")
    resp_req = SimpleNamespace(send_message=AsyncMock())
    await view.btn_request_cancel.callback(
        SimpleNamespace(user=owner, channel=vc_channel, message=control_msg, response=resp_req)  # type: ignore[arg-type]
    )
    confirm_view = resp_req.send_message.call_args.kwargs["view"]
    assert isinstance(confirm_view, ConfirmCancelTicketView)
    vc_channel.delete.assert_not_awaited()

    # Clicking "Không huỷ" keeps voice channel alive
    resp_abort = SimpleNamespace(edit_message=AsyncMock())
    await confirm_view.btn_abort.callback(
        SimpleNamespace(user=owner, channel=vc_channel, response=resp_abort)  # type: ignore[arg-type]
    )
    assert "giữ lại" in resp_abort.edit_message.call_args.kwargs["content"]
    vc_channel.delete.assert_not_awaited()

    # Clicking "Xác nhận huỷ phòng" deletes the voice channel
    resp_confirm = SimpleNamespace(edit_message=AsyncMock())
    await confirm_view.btn_confirm.callback(
        SimpleNamespace(user=owner, channel=vc_channel, response=resp_confirm)  # type: ignore[arg-type]
    )
    vc_channel.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_idle_text_and_voice_tickets_auto_delete_after_15_minutes(tmp_path) -> None:
    bot = DiscordGeminiBot(_make_config(tmp_path))
    now_ts = 1_800_000_000
    cat_id = bot.config.ticket_interview_category_id

    async def _empty_history(limit: int = 25):
        yield SimpleNamespace(author=SimpleNamespace(bot=True))

    async def _human_history(limit: int = 25):
        yield SimpleNamespace(author=SimpleNamespace(bot=True))
        yield SimpleNamespace(author=SimpleNamespace(bot=False))

    # Text rooms
    ch_text_idle_expired = SimpleNamespace(
        id=1,
        topic=build_ticket_channel_topic(TICKET_TYPES["khieu_nai"], "A", 11, now_ts - TICKET_IDLE_DELETE_SECONDS - 10),
        history=_empty_history,
        delete=AsyncMock(),
    )
    ch_text_active_history = SimpleNamespace(
        id=2,
        topic=build_ticket_channel_topic(TICKET_TYPES["thi"], "B", 12, now_ts - 1200),
        history=_human_history,
        delete=AsyncMock(),
    )

    # Voice interview mics
    vc_idle_expired = SimpleNamespace(
        id=101,
        name="Phỏng vấn Empty_User",
        type=discord.ChannelType.voice,
        category_id=cat_id,
        category=SimpleNamespace(id=cat_id, name="PHÒNG MÔ PHỔNG"),
        created_at=datetime.fromtimestamp(now_ts - TICKET_IDLE_DELETE_SECONDS - 30, tz=timezone.utc),
        members=[],
        delete=AsyncMock(),
    )
    vc_idle_fresh = SimpleNamespace(
        id=102,
        name="Phỏng vấn Fresh_User",
        type=discord.ChannelType.voice,
        category_id=cat_id,
        category=SimpleNamespace(id=cat_id, name="PHÒNG MÔ PHỔNG"),
        created_at=datetime.fromtimestamp(now_ts - 300, tz=timezone.utc),
        members=[],
        delete=AsyncMock(),
    )
    vc_joined_live = SimpleNamespace(
        id=103,
        name="Phỏng vấn Joined_Live",
        type=discord.ChannelType.voice,
        category_id=cat_id,
        category=SimpleNamespace(id=cat_id, name="PHÒNG MÔ PHỔNG"),
        created_at=datetime.fromtimestamp(now_ts - 1200, tz=timezone.utc),
        members=[],
        delete=AsyncMock(),
    )
    bot.ticket_manager.record_voice_state(
        _FakeMember(50, "Human"),  # type: ignore[arg-type]
        SimpleNamespace(channel=None),  # type: ignore[arg-type]
        SimpleNamespace(channel=vc_joined_live),  # type: ignore[arg-type]
    )
    vc_has_current_member = SimpleNamespace(
        id=104,
        name="Phỏng vấn Active_Now",
        type=discord.ChannelType.voice,
        category_id=cat_id,
        category=SimpleNamespace(id=cat_id, name="PHÒNG MÔ PHỔNG"),
        created_at=datetime.fromtimestamp(now_ts - 1200, tz=timezone.utc),
        members=[_FakeMember(51, "HumanNow")],
        delete=AsyncMock(),
    )
    vc_unrelated = SimpleNamespace(
        id=105,
        name="General Voice",
        type=discord.ChannelType.voice,
        category_id=cat_id,
        category=SimpleNamespace(id=cat_id, name="PHÒNG MÔ PHỔNG"),
        created_at=datetime.fromtimestamp(now_ts - 3600, tz=timezone.utc),
        members=[],
        delete=AsyncMock(),
    )

    fake_guild = SimpleNamespace(
        text_channels=[ch_text_idle_expired, ch_text_active_history],
        voice_channels=[vc_idle_expired, vc_idle_fresh, vc_joined_live, vc_has_current_member, vc_unrelated],
    )
    bot._connection._guilds = {1: fake_guild}  # type: ignore[attr-defined]

    deleted = await bot.ticket_manager.sweep_idle_ticket_rooms(now_unix=now_ts)
    assert deleted == 2
    ch_text_idle_expired.delete.assert_awaited_once()
    ch_text_active_history.delete.assert_not_awaited()
    vc_idle_expired.delete.assert_awaited_once()
    vc_idle_fresh.delete.assert_not_awaited()
    vc_joined_live.delete.assert_not_awaited()
    vc_has_current_member.delete.assert_not_awaited()
    vc_unrelated.delete.assert_not_awaited()

    # Panel view sanity check: 3 persistent buttons with updated #1 label
    panel = TicketPanelView(bot)
    labels = [item.label for item in panel.children if isinstance(item, discord.ui.Button)]
    assert labels == [
        "1. Tạo mic phỏng vấn",
        "2. Tạo phòng thi",
        "3. Tạo phòng khiếu nại riêng",
    ]
