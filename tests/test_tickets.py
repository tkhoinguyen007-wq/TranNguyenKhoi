"""Unit tests for the `/tickets` private room system."""

from __future__ import annotations

import time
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
    build_ticket_channel_topic,
    extract_ticket_created_timestamp,
    extract_ticket_owner_id,
    format_cooldown_remaining,
    format_ticket_channel_name,
    format_ticket_menu_text,
    has_required_ticket_role,
    is_ticket_channel,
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
    ) -> None:
        self.id = user_id
        self.name = name
        self.display_name = display_name or name
        self.mention = f"<@{user_id}>"
        self.roles = roles or []
        self.guild_permissions = SimpleNamespace(administrator=admin)


def _make_role(role_id: int, name: str, *, is_default: bool = False, admin: bool = False) -> _FakeRole:
    return _FakeRole(role_id, name, is_default=is_default, admin=admin)


def test_ticket_menu_text_and_naming_and_roles() -> None:
    text = format_ticket_menu_text()
    assert "MENU TẠO PHÒNG" in text
    assert "1. Tạo phòng phỏng vấn." in text
    assert "2. Tạo phòng thi." in text
    assert "3. Tạo phòng khiếu nại riêng." in text

    assert format_ticket_channel_name("Tran_Nguyen_Khoi", "phong_van") == "tran-nguyen-khoi-phong-van"
    assert format_ticket_channel_name("Nguyễn Văn A", "thi") == "nguyen-van-a-phong-thi"
    assert format_ticket_channel_name("Hatsune_Miku", "khieu_nai") == "hatsune-miku-khieu-nai-rieng"

    member_user = SimpleNamespace(roles=[_make_role(1, "Member")])
    helper_user = SimpleNamespace(roles=[_make_role(2, "Helper - STAFF")])
    no_role_user = SimpleNamespace(roles=[])

    assert has_required_ticket_role(member_user, "member") is True
    assert has_required_ticket_role(member_user, "helper") is False
    assert has_required_ticket_role(helper_user, "helper") is True
    assert has_required_ticket_role(no_role_user, "member") is False
    assert format_cooldown_remaining(275) == "4 phút 35 giây"
    assert format_cooldown_remaining(45) == "45 giây"


def test_private_ticket_overwrites_restrict_to_creator_and_managers() -> None:
    default_role = _make_role(0, "@everyone", is_default=True)
    member_role = _make_role(1, "Member")
    helper_role = _make_role(2, "Helper - STAFF")
    md_role = _make_role(3, "Manager Department")
    ql_role = _make_role(4, "Người quản lí")
    creator = _FakeMember(555, "Player_One")
    bot_me = _FakeMember(999, "Bot")
    guild = SimpleNamespace(
        default_role=default_role,
        me=bot_me,
        roles=[default_role, member_role, helper_role, md_role, ql_role],
    )

    overwrites = build_private_ticket_overwrites(guild, creator)  # type: ignore[arg-type]
    assert overwrites[default_role].view_channel is False
    assert overwrites[creator].view_channel is True
    assert overwrites[creator].send_messages is True
    assert overwrites[md_role].view_channel is True
    assert overwrites[ql_role].view_channel is True
    assert member_role not in overwrites
    assert helper_role not in overwrites


@pytest.mark.asyncio
async def test_create_ticket_room_enforces_roles_category_and_5min_cooldown(tmp_path) -> None:
    bot = DiscordGeminiBot(_make_config(tmp_path))
    bot._register_commands()
    assert "tickets" in {cmd.name for cmd in bot.tree.get_commands()}

    # 1. Member user cannot open "Phòng thi" (requires Helper)
    member_role = _make_role(1, "Member")
    member_user = _FakeMember(
        1001,
        "MemberUser",
        display_name="Member_One",
        roles=[member_role],
    )
    resp_denied = SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock())
    inter_denied = SimpleNamespace(
        user=member_user,
        guild=SimpleNamespace(),
        channel=SimpleNamespace(),
        response=resp_denied,
        followup=SimpleNamespace(send=AsyncMock()),
    )
    await bot.ticket_manager.create_ticket_room(inter_denied, "thi")  # type: ignore[arg-type]
    resp_denied.send_message.assert_awaited_once()
    assert "Helper" in resp_denied.send_message.call_args.args[0]

    # 2. Member user CAN open "Phòng phỏng vấn" inside PHÒNG MÔ PHỔNG
    created_channel = SimpleNamespace(
        id=777001,
        mention="<#777001>",
        send=AsyncMock(),
        delete=AsyncMock(),
    )
    target_cat = SimpleNamespace(id=bot.config.exam_category_id, name="PHÒNG MÔ PHỔNG")
    default_role = _make_role(0, "@everyone", is_default=True)
    md_role = _make_role(3, "Manager Department")
    guild = SimpleNamespace(
        default_role=default_role,
        me=_FakeMember(999, "Bot"),
        roles=[default_role, member_role, md_role],
        categories=[target_cat],
        create_text_channel=AsyncMock(return_value=created_channel),
    )
    resp_ok = SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock())
    followup_ok = SimpleNamespace(send=AsyncMock())
    inter_ok = SimpleNamespace(
        user=member_user,
        guild=guild,
        channel=SimpleNamespace(category=None),
        response=resp_ok,
        followup=followup_ok,
    )
    await bot.ticket_manager.create_ticket_room(inter_ok, "phong_van")  # type: ignore[arg-type]

    guild.create_text_channel.assert_awaited_once()
    call_kwargs = guild.create_text_channel.call_args.kwargs
    assert call_kwargs["name"] == "member-one-phong-van"
    assert call_kwargs["category"] is target_cat
    assert call_kwargs["topic"].startswith("TICKET | Phòng phỏng vấn")
    assert "(ID: 1001)" in call_kwargs["topic"]
    created_channel.send.assert_awaited_once()
    assert isinstance(created_channel.send.call_args.kwargs["view"], TicketRoomControlView)

    # Cancel scheduled idle background task from test
    for t in list(bot.ticket_manager._idle_tasks.values()):
        t.cancel()

    # 3. Trying to create another room immediately hits 5-minute cooldown
    resp_cd = SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock())
    inter_cd = SimpleNamespace(
        user=member_user,
        guild=guild,
        channel=SimpleNamespace(category=None),
        response=resp_cd,
        followup=SimpleNamespace(send=AsyncMock()),
    )
    await bot.ticket_manager.create_ticket_room(inter_cd, "khieu_nai")  # type: ignore[arg-type]
    resp_cd.send_message.assert_awaited_once()
    assert "Vui lòng đợi" in resp_cd.send_message.call_args.args[0]
    assert bot.ticket_manager.remaining_cooldown(1001) > 0

    # After 5 minutes elapsed, cooldown clears
    assert (
        bot.ticket_manager.remaining_cooldown(
            1001, now=time.time() + TICKET_CREATE_COOLDOWN_SECONDS + 1
        )
        == 0
    )


@pytest.mark.asyncio
async def test_cancel_button_requires_confirmation_and_deletes_on_confirm(tmp_path) -> None:
    bot = DiscordGeminiBot(_make_config(tmp_path))
    spec = TICKET_TYPES["khieu_nai"]
    topic = build_ticket_channel_topic(spec, "Member_One", 1001, 1700000000)
    room_channel = SimpleNamespace(id=888001, topic=topic, delete=AsyncMock())

    assert is_ticket_channel(room_channel) is True
    assert extract_ticket_owner_id(room_channel) == 1001
    assert extract_ticket_created_timestamp(room_channel) == 1700000000

    # Random outsider cannot cancel
    outsider = SimpleNamespace(
        id=2002, roles=[], guild_permissions=SimpleNamespace(administrator=False)
    )
    resp_out = SimpleNamespace(send_message=AsyncMock())
    view = TicketRoomControlView(bot)
    await view.btn_request_cancel.callback(
        SimpleNamespace(user=outsider, channel=room_channel, response=resp_out)  # type: ignore[arg-type]
    )
    resp_out.send_message.assert_awaited_once()
    assert "Chỉ người tạo phòng" in resp_out.send_message.call_args.args[0]
    room_channel.delete.assert_not_awaited()

    # Owner clicks Huỷ phòng -> receives confirmation view, room NOT deleted yet
    owner = SimpleNamespace(
        id=1001, roles=[], guild_permissions=SimpleNamespace(administrator=False)
    )
    resp_req = SimpleNamespace(send_message=AsyncMock())
    await view.btn_request_cancel.callback(
        SimpleNamespace(user=owner, channel=room_channel, response=resp_req)  # type: ignore[arg-type]
    )
    confirm_view = resp_req.send_message.call_args.kwargs["view"]
    assert isinstance(confirm_view, ConfirmCancelTicketView)
    room_channel.delete.assert_not_awaited()

    # Clicking "Không huỷ" keeps room alive
    resp_abort = SimpleNamespace(edit_message=AsyncMock())
    await confirm_view.btn_abort.callback(
        SimpleNamespace(user=owner, channel=room_channel, response=resp_abort)  # type: ignore[arg-type]
    )
    assert "giữ lại" in resp_abort.edit_message.call_args.kwargs["content"]
    room_channel.delete.assert_not_awaited()

    # Clicking "Xác nhận huỷ phòng" deletes the channel
    resp_confirm = SimpleNamespace(edit_message=AsyncMock())
    await confirm_view.btn_confirm.callback(
        SimpleNamespace(user=owner, channel=room_channel, response=resp_confirm)  # type: ignore[arg-type]
    )
    room_channel.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_idle_ticket_rooms_auto_delete_after_15_minutes_only_when_no_chat(tmp_path) -> None:
    bot = DiscordGeminiBot(_make_config(tmp_path))
    now_ts = 1_800_000_000

    async def _empty_history(limit: int = 25):
        yield SimpleNamespace(author=SimpleNamespace(bot=True))

    async def _human_history(limit: int = 25):
        yield SimpleNamespace(author=SimpleNamespace(bot=True))
        yield SimpleNamespace(author=SimpleNamespace(bot=False))

    # 1. Idle >= 15m, only bot message -> MUST be deleted
    ch_idle_expired = SimpleNamespace(
        id=1,
        topic=build_ticket_channel_topic(TICKET_TYPES["phong_van"], "A", 11, now_ts - TICKET_IDLE_DELETE_SECONDS - 10),
        history=_empty_history,
        delete=AsyncMock(),
    )
    # 2. Idle < 15m -> MUST stay
    ch_idle_fresh = SimpleNamespace(
        id=2,
        topic=build_ticket_channel_topic(TICKET_TYPES["thi"], "B", 12, now_ts - 300),
        history=_empty_history,
        delete=AsyncMock(),
    )
    # 3. >= 15m, but has human chat in Discord history (restart-safe) -> MUST stay
    ch_active_history = SimpleNamespace(
        id=3,
        topic=build_ticket_channel_topic(TICKET_TYPES["khieu_nai"], "C", 13, now_ts - 1200),
        history=_human_history,
        delete=AsyncMock(),
    )
    # 4. >= 15m, tracked live via record_room_message -> MUST stay
    ch_active_live = SimpleNamespace(
        id=4,
        topic=build_ticket_channel_topic(TICKET_TYPES["phong_van"], "D", 14, now_ts - 1200),
        history=_empty_history,
        delete=AsyncMock(),
    )
    bot.ticket_manager.record_room_message(
        SimpleNamespace(channel=ch_active_live, author=SimpleNamespace(bot=False))  # type: ignore[arg-type]
    )
    # 5. Unrelated /thithu exam room -> MUST stay untouched
    ch_exam = SimpleNamespace(
        id=5,
        topic=f"Phòng thi Support của E (ID: 15) | CREATED:{now_ts - 2000}",
        history=_empty_history,
        delete=AsyncMock(),
    )

    fake_guild = SimpleNamespace(
        text_channels=[ch_idle_expired, ch_idle_fresh, ch_active_history, ch_active_live, ch_exam]
    )
    # Override bot.guilds property via client connection mock
    bot._connection._guilds = {1: fake_guild}  # type: ignore[attr-defined]

    deleted = await bot.ticket_manager.sweep_idle_ticket_rooms(now_unix=now_ts)
    assert deleted == 1
    ch_idle_expired.delete.assert_awaited_once()
    ch_idle_fresh.delete.assert_not_awaited()
    ch_active_history.delete.assert_not_awaited()
    ch_active_live.delete.assert_not_awaited()
    ch_exam.delete.assert_not_awaited()

    # Panel view sanity check: 3 persistent buttons
    panel = TicketPanelView(bot)
    labels = [item.label for item in panel.children if isinstance(item, discord.ui.Button)]
    assert labels == [
        "1. Tạo phòng phỏng vấn",
        "2. Tạo phòng thi",
        "3. Tạo phòng khiếu nại riêng",
    ]
