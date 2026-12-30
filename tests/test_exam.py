"""Unit tests for the Ticket-style SA-MP Exam & Practice system."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.ai_service import GeminiChatService
from src.bot import DiscordGeminiBot
from src.config import BotConfig
from src.exam_manager import (
    ExamManager,
    ExamSession,
    build_ticket_overwrites,
    can_access_exam_mode,
    extract_json_object,
    format_exam_panel_text,
    format_exam_room_name,
)
from src.samp_rules import (
    MAX_PRACTICE_ERRORS_PER_SCENARIO,
    MAX_PRACTICE_RULES,
    MAX_PRACTICE_SCENARIOS,
    SAMP_RULES,
    build_advisors_exam_config,
    build_md_exam_config,
    build_practice_exam_config,
    build_support_exam_config,
    compute_exam_score,
    sample_rules,
    sample_scenario_rule_sets,
)


def test_samp_rule_catalog_and_mode_specs() -> None:
    assert len(SAMP_RULES) >= MAX_PRACTICE_RULES
    codes = {r.code for r in SAMP_RULES}
    assert {"CR", "CR2", "DM", "KOS", "SK", "RK", "MG", "PG", "LTA"}.issubset(codes)

    picked = sample_rules(20)
    assert len(picked) == 20
    assert len({r.code for r in picked}) == 20

    sup = build_support_exam_config()
    assert sup.num_rules == 4
    assert sup.rule_seconds == 240
    assert sup.scenario_seconds == 300
    assert sup.max_rule_points == 1.0
    assert sup.max_scenario_points == 3.0
    assert sup.max_staff_points == 6.0
    assert sup.max_total_points() == 10.0
    assert sup.required_roles == ("helper",)

    adv = build_advisors_exam_config()
    assert adv.num_rules == 6
    assert adv.rule_seconds == 360
    assert adv.scenario_seconds == 500
    assert adv.max_rule_points == 1.5
    assert adv.max_scenario_points == 3.5
    assert adv.max_staff_points == 5.0
    assert adv.max_total_points() == 10.0
    assert adv.required_roles == ("support",)

    md = build_md_exam_config()
    assert md.num_rules == 20
    assert md.rule_seconds == 1200
    assert md.scenario_seconds == 500
    assert sum(md.scenario_error_counts) == 10
    assert md.max_total_points(include_staff=False) == 10.0
    assert md.max_total_points(include_staff=True) == 15.0
    assert md.staff_is_optional_reserve is True
    assert md.required_roles == ("support",)


def test_practice_bounds_validation() -> None:
    ok = build_practice_exam_config(MAX_PRACTICE_RULES, MAX_PRACTICE_SCENARIOS, MAX_PRACTICE_ERRORS_PER_SCENARIO)
    assert ok.num_rules == 37
    assert ok.rule_seconds == 37 * 60
    assert ok.scenario_error_counts == (10, 10, 10)
    assert ok.scenario_seconds == 30 * 50

    ex8 = build_practice_exam_config(5, 1, 8)
    assert ex8.rule_seconds == 300
    assert ex8.scenario_seconds == 400

    with pytest.raises(ValueError):
        build_practice_exam_config(38, 1, 4)
    with pytest.raises(ValueError):
        build_practice_exam_config(5, 4, 4)
    with pytest.raises(ValueError):
        build_practice_exam_config(5, 1, 11)
    with pytest.raises(ValueError):
        build_practice_exam_config(0, 0, 1)


def test_deterministic_scoring_rules_scenarios_and_staff() -> None:
    sup = build_support_exam_config()
    rules = sample_rules(4)
    # 2 full (+0.25 each), 1 partial (+0.15), 1 wrong (0) => 0.65
    rubric = {
        "rules": [
            {"code": rules[0].code, "english_ok": True, "definition_ok": True, "note": "Chuẩn"},
            {"code": rules[1].code, "english_ok": True, "definition_ok": True, "note": "Chuẩn"},
            {"code": rules[2].code, "english_ok": False, "definition_ok": True, "note": "Thiếu tên tiếng Anh"},
            {"code": rules[3].code, "english_ok": False, "definition_ok": False, "note": "Sai"},
        ],
        "scenarios": [
            {"index": 1, "matched_codes": ["DM", "MG"], "note": "Đủ"},
            {"index": 2, "matched_codes": ["CR", "RK", "LTA"], "note": "Thiếu 1 lỗi"},
        ],
        "staff_commands": [
            {"index": 1, "score_ratio": 1.0, "note": "Đúng"},
            {"index": 2, "score_ratio": 0.5, "note": "Thiếu ý"},
        ],
        "staff_cases": [
            {
                "case_index": 1,
                "sub_scores": [
                    {"label": "a", "score_ratio": 1.0, "note": "Tốt"},
                    {"label": "b", "score_ratio": 1.0, "note": "Tốt"},
                    {"label": "c", "score_ratio": 0.5, "note": "Ổn"},
                    {"label": "d", "score_ratio": 0.5, "note": "Dính nhẹ bẫy"},
                ],
            }
        ],
        "overall_comment": "Khá tốt.",
    }
    score = compute_exam_score(
        sup,
        rules,
        [["DM", "MG"], ["CR", "RK", "LTA", "SK"]],
        rubric,
        include_staff=True,
    )
    assert score.rule_score == 0.65
    assert score.scenario_score == 2.5  # 5 matched * 0.5
    assert score.staff_score == 4.25  # 0.5 + 0.25 + 1.0 + 1.0 + 0.5 + 1.0
    assert score.total_score == 7.4
    assert score.total_max == 10.0

    # Support cap when NO English names provided at all (4 * 0.15 = 0.60 <= 0.75)
    no_eng_rubric = {
        "rules": [
            {"code": r.code, "english_ok": False, "definition_ok": True, "note": "Thiếu tên TA"}
            for r in rules
        ],
        "scenarios": [],
        "staff_commands": [],
        "staff_cases": [],
    }
    score_no_eng = compute_exam_score(sup, rules, [[], []], no_eng_rubric, include_staff=False)
    assert score_no_eng.rule_score == 0.6

    # Advisors 0.35/error scoring
    adv = build_advisors_exam_config()
    adv_score = compute_exam_score(
        adv,
        [],
        [["DM", "MG", "CR", "RK"], ["SK", "LTA", "PG", "BH", "NJ", "CS"]],
        {
            "scenarios": [
                {"index": 1, "matched_codes": ["DM", "MG", "CR", "RK"]},
                {"index": 2, "matched_codes": ["SK", "LTA", "PG", "BH", "NJ", "CS"]},
            ]
        },
        include_staff=False,
    )
    assert adv_score.scenario_score == 3.5


def test_role_gating_and_json_parser() -> None:
    helper = SimpleNamespace(roles=[SimpleNamespace(name="Helper - STAFF")])
    support = SimpleNamespace(roles=[SimpleNamespace(name="Support - STAFF")])
    manager_only = SimpleNamespace(roles=[SimpleNamespace(name="Manager Department")])
    member = SimpleNamespace(roles=[SimpleNamespace(name="Member")])

    # Support exam -> strictly requires Helper role
    assert can_access_exam_mode(helper, ("helper",)) is True
    assert can_access_exam_mode(support, ("helper",)) is False
    assert can_access_exam_mode(manager_only, ("helper",)) is False
    assert can_access_exam_mode(member, ("helper",)) is False

    # Advisors & M.D exams -> strictly require Support role
    assert can_access_exam_mode(support, ("support",)) is True
    assert can_access_exam_mode(helper, ("support",)) is False
    assert can_access_exam_mode(manager_only, ("support",)) is False
    assert can_access_exam_mode(member, ("support",)) is False

    # Practice -> open to all roles
    assert can_access_exam_mode(member, ()) is True
    assert can_access_exam_mode(helper, ()) is True
    assert can_access_exam_mode(support, ()) is True
    assert can_access_exam_mode(manager_only, ()) is True

    parsed = extract_json_object('```json\n{"rules": [{"code": "DM"}]}\n```')
    assert parsed["rules"][0]["code"] == "DM"
    panel_text = format_exam_panel_text()
    assert "LUYỆN TẬP / MÔ PHỎNG BÀI THI" in panel_text
    assert "1. Bài thi SUPPORT" in panel_text
    assert "2. Bài thi Manager Department" in panel_text
    assert "3. Bài thi Advisors" in panel_text
    assert "4. Luyện tập" in panel_text

    # Verify private ticket channel overwrites hide from @everyone and allow candidate + managers only
    class FakeRole:
        def __init__(self, name: str, *, default: bool = False, admin: bool = False) -> None:
            self.name = name
            self._default = default
            self.permissions = SimpleNamespace(administrator=admin, manage_guild=False)

        def is_default(self) -> bool:
            return self._default

    class FakeMember:
        def __init__(self, uid: int) -> None:
            self.id = uid

    everyone_role = FakeRole("@everyone", default=True)
    mgr_role = FakeRole("Manager Department")
    normal_role = FakeRole("Member")
    bot_me = FakeMember(999)
    candidate_user = FakeMember(123)
    fake_guild = SimpleNamespace(default_role=everyone_role, roles=[everyone_role, mgr_role, normal_role], me=bot_me)
    overwrites = build_ticket_overwrites(fake_guild, candidate_user)  # type: ignore[arg-type]
    assert overwrites[everyone_role].view_channel is False
    assert overwrites[candidate_user].view_channel is True
    assert overwrites[mgr_role].view_channel is True
    assert normal_role not in overwrites

    # Verify #(ten-nguoi-tao)-(che-do) room name formatting
    assert format_exam_room_name("Tran_Nguyen_Khoi", "support") == "tran-nguyen-khoi-support"
    assert format_exam_room_name("[QTV] Khôi", "practice") == "qtv-khoi-luyen-tap"
    assert format_exam_room_name("Nguyễn Văn A", "md") == "nguyen-van-a-md"
    assert format_exam_room_name("Hatsune Miku", "advisors") == "hatsune-miku-advisors"


@pytest.mark.asyncio
async def test_exam_manager_anti_edit_snapshot_and_log_ai() -> None:
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    manager = ExamManager(bot)

    session = ExamSession(
        session_id="abc12345",
        user_id=777,
        user_display="Tran_Nguyen_Khoi",
        thread_id=999001,
        config=build_practice_exam_config(4, 0, 1),
        asked_rules=sample_rules(4),
        scenario_rule_sets=[],
        accepting_answers=True,
        current_stage="rules",
    )
    manager._active_by_user[777] = session
    manager._active_by_thread[999001] = session

    msg = SimpleNamespace(
        channel=SimpleNamespace(id=999001),
        author=SimpleNamespace(id=777),
        content="CR: Car Ramming - tông xe gây thương vong",
    )
    assert manager.record_thread_message(msg) is True  # type: ignore[arg-type]
    assert len(session.stage_answers["rules"]) == 1

    # After deadline closes answers, new messages are ignored for grading
    session.accepting_answers = False
    late_msg = SimpleNamespace(
        channel=SimpleNamespace(id=999001),
        author=SimpleNamespace(id=777),
        content="Late edit attempt",
    )
    assert manager.record_thread_message(late_msg) is True  # type: ignore[arg-type]
    assert len(session.stage_answers["rules"]) == 1

    # Verify concise #log-ai log output
    fake_log_ch = SimpleNamespace(send=AsyncMock())
    bot.get_channel = lambda cid: fake_log_ch if cid == config.event_log_channel_id else None  # type: ignore[method-assign]
    score = compute_exam_score(
        session.config,
        session.asked_rules,
        [],
        {"rules": [{"code": session.asked_rules[0].code, "english_ok": True, "definition_ok": True}]},
        include_staff=False,
    )
    await manager._log_exam_result(session, score)
    assert fake_log_ch.send.await_count == 1
    logged = fake_log_ch.send.call_args.args[0]
    assert "777" in logged
    assert "Tran_Nguyen_Khoi" in logged
    assert "0.25 / 1" in logged
    assert "Luyện tập" in logged


@pytest.mark.asyncio
async def test_start_exam_creates_named_private_ticket_channel(tmp_path) -> None:
    import discord
    from unittest.mock import MagicMock, patch

    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        event_file=tmp_path / "events.json",
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    await bot.event_store.set_user_character_name(555, "Tran_Nguyen_Khoi")

    class FakeRole:
        def __init__(self, name: str, *, default: bool = False) -> None:
            self.name = name
            self._default = default
            self.permissions = SimpleNamespace(administrator=False, manage_guild=False)

        def is_default(self) -> bool:
            return self._default

    class FakeUser:
        def __init__(self) -> None:
            self.id = 555
            self.name = "_ngkhoi.9999"
            self.display_name = "[QTV]Khoi"
            self.roles = [FakeRole("Helper")]

    created_channel = SimpleNamespace(
        id=888001,
        mention="<#888001>",
        topic="Phòng thi Thi thử Support của Tran_Nguyen_Khoi (ID: 555)",
        send=AsyncMock(),
    )
    everyone = FakeRole("@everyone", default=True)
    mgr = FakeRole("Manager Department")
    bot_me = FakeUser()
    bot_me.id = 999
    target_exam_category = SimpleNamespace(id=1587539500362367106, name="PHÒNG MÔ PHỔNG")
    other_category = SimpleNamespace(id=111, name="Other")
    open_channels: list = []
    fake_guild = SimpleNamespace(
        default_role=everyone,
        roles=[everyone, mgr],
        categories=[other_category, target_exam_category],
        text_channels=open_channels,
        me=bot_me,
        create_text_channel=AsyncMock(return_value=created_channel),
    )
    # Build a MagicMock passing isinstance(..., discord.TextChannel)
    fake_parent_ch = MagicMock(spec=discord.TextChannel)
    fake_parent_ch.category = other_category

    interaction = SimpleNamespace(
        user=FakeUser(),
        channel=fake_parent_ch,
        guild=fake_guild,
        response=SimpleNamespace(defer=AsyncMock(), send_message=AsyncMock()),
        followup=SimpleNamespace(send=AsyncMock()),
    )

    with patch.object(bot.exam_manager, "_run_exam_flow", new=AsyncMock()):
        await bot.exam_manager.start_exam(interaction, build_support_exam_config())  # type: ignore[arg-type]

    assert fake_guild.create_text_channel.await_count == 1
    call_kwargs = fake_guild.create_text_channel.call_args.kwargs
    assert call_kwargs["name"] == "tran-nguyen-khoi-support"
    assert call_kwargs["category"] is target_exam_category
    assert call_kwargs["overwrites"][everyone].view_channel is False
    assert call_kwargs["overwrites"][mgr].view_channel is True
    assert interaction.followup.send.await_count == 1
    assert "<#888001>" in interaction.followup.send.call_args.args[0]

    # Even after exam ends (cleared from _active_by_user), if room is still open in guild -> block 2nd room!
    bot.exam_manager._active_by_user.clear()
    open_channels.append(created_channel)
    inter2 = SimpleNamespace(
        user=FakeUser(),
        channel=fake_parent_ch,
        guild=fake_guild,
        response=SimpleNamespace(defer=AsyncMock(), send_message=AsyncMock()),
        followup=SimpleNamespace(send=AsyncMock()),
    )
    await bot.exam_manager.start_exam(inter2, build_support_exam_config())  # type: ignore[arg-type]
    assert fake_guild.create_text_channel.await_count == 1
    assert inter2.response.send_message.await_count == 1
    assert "chỉ được tạo **1 phòng**" in inter2.response.send_message.call_args.args[0]


@pytest.mark.asyncio
async def test_ingame_name_validation_and_resignation_auto_prune(tmp_path) -> None:
    from src.events import (
        EventStore,
        is_resign_approval,
        is_valid_ingame_name,
        parse_resign_application,
    )

    assert is_valid_ingame_name("Tran_Nguyen_Khoi") is True
    assert is_valid_ingame_name("Vu_Viet_Duc") is True
    assert is_valid_ingame_name("Tran Nguyen Khoi") is False
    assert is_valid_ingame_name("Khoi") is False
    assert is_valid_ingame_name("_Khoi") is False

    form_ok = "[Đơn xin nghỉ việc]\n\nTên: Vu_Viet_Duc\nChức vụ: Helper\nLý dó: bận"
    assert parse_resign_application(form_ok) == "Vu_Viet_Duc"
    form_space = "Đơn xin nghỉ việc]\n\nTên: Jamal Musiala\nChức vụ: Helper\nLý do: bận"
    assert parse_resign_application(form_space) == "Jamal_Musiala"
    assert parse_resign_application("Chào mọi người") is None

    assert is_resign_approval("Duyệt ! Cảm ơn bạn đã đóng góp") is True
    assert is_resign_approval("**Duyệt !! Cảm Ơn Bạn**") is True
    assert is_resign_approval("Không duyệt !\nĐã xử lí blacklist") is False

    store = EventStore(file_path=tmp_path / "events.json")
    await store.update_staff_roster(["Tran_Nguyen_Khoi", "Hatsune_Miku"])
    await store.set_user_character_name(101, "Tran_Nguyen_Khoi")
    await store.set_user_character_name(102, "Vu_Viet_Duc")
    await store.set_user_character_name(103, "Hatsune_Miku")

    # 102 resigned (approved) and is NOT in #danh-sach-doi-ngu -> MUST be pruned!
    # 103 had an old approved resignation, but IS active in #danh-sach-doi-ngu -> MUST be kept!
    # 101 never resigned -> MUST be kept!
    pruned = await store.prune_resigned_user_characters(
        {102: "Vu_Viet_Duc", 103: "Hatsune_Miku"}
    )
    assert pruned == [(102, "Vu_Viet_Duc")]
    assert store.get_user_character_name(102) is None
    assert store.get_user_character_name(101) == "Tran_Nguyen_Khoi"
    assert store.get_user_character_name(103) == "Hatsune_Miku"


@pytest.mark.asyncio
async def test_run_exam_flow_sends_unified_embeds_end_to_end(tmp_path) -> None:
    import json
    from unittest.mock import MagicMock, patch
    import discord

    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        event_file=tmp_path / "events.json",
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    manager = bot.exam_manager

    cfg = build_practice_exam_config(2, 1, 2)
    asked_rules = sample_rules(2)
    sc_sets = sample_scenario_rule_sets((2,))
    session = ExamSession(
        session_id="e2e12345",
        user_id=777,
        user_display="Tran_Nguyen_Khoi",
        thread_id=123456,
        config=cfg,
        asked_rules=asked_rules,
        scenario_rule_sets=sc_sets,
    )
    manager._active_by_user[777] = session
    manager._active_by_thread[123456] = session

    sent_calls: list[dict] = []

    async def fake_send(*args, **kwargs):
        sent_calls.append({"args": args, "kwargs": kwargs})
        return SimpleNamespace(edit=AsyncMock())

    fake_ch = MagicMock(spec=discord.TextChannel)
    fake_ch.id = 123456
    fake_ch.send = AsyncMock(side_effect=fake_send)
    fake_ch.set_permissions = AsyncMock()
    fake_ch.guild = SimpleNamespace(get_member=lambda _uid: None)

    gen_payload = json.dumps(
        {
            "scenarios": [
                {"index": 1, "text": "Nhân vật A và B gây rối tại bệnh viện.", "expected_codes": [r.code for r in sc_sets[0]]}
            ],
            "staff_commands": [],
            "staff_cases": [],
        },
        ensure_ascii=False,
    )
    grade_payload = json.dumps(
        {
            "rules": [{"code": r.code, "english_ok": True, "definition_ok": True, "note": "Chuẩn"} for r in asked_rules],
            "scenarios": [{"index": 1, "matched_codes": [sc_sets[0][0].code], "note": "Thiếu 1 lỗi"}],
            "staff_commands": [],
            "staff_cases": [],
            "overall_comment": "Tốt!",
        },
        ensure_ascii=False,
    )

    async def instant_wait(_thread, sess, _secs):
        sess.stage_answers[sess.current_stage].append("Câu trả lời test")

    with (
        patch.object(bot.ai_service, "generate_stateless", new=AsyncMock(side_effect=[gen_payload, grade_payload])),
        patch.object(manager, "_wait_for_stage", new=AsyncMock(side_effect=instant_wait)),
        patch.object(manager, "_log_exam_result", new=AsyncMock()),
    ):
        await manager._run_exam_flow(fake_ch, session)

    # Every single message sent inside the exam room must be an Embed (no mixed plain text!)
    assert len(sent_calls) >= 6
    for call in sent_calls:
        assert not call["args"], f"Unexpected plain text message: {call['args']}"
        assert isinstance(call["kwargs"].get("embed"), discord.Embed)
    titles = [c["kwargs"]["embed"].title for c in sent_calls]
    assert any("PHẦN 1" in (t or "") for t in titles)
    assert any("PHẦN 2" in (t or "") for t in titles)
    assert any("KẾT QUẢ" in (t or "") for t in titles)
    assert not any("SỰ CỐ PHÒNG THI" in (t or "") for t in titles)


@pytest.mark.asyncio
async def test_finished_exam_rooms_auto_delete_after_1_hour() -> None:
    from src.exam_manager import FINISHED_ROOM_TTL_SECONDS, extract_room_done_timestamp

    now_ts = 1_800_000_000
    expired_room = SimpleNamespace(
        id=1,
        topic=f"Phòng thi Luyện tập của Khoi (ID: 10) | DONE:{now_ts - FINISHED_ROOM_TTL_SECONDS - 10}",
        delete=AsyncMock(),
    )
    fresh_done_room = SimpleNamespace(
        id=2,
        topic=f"Phòng thi Luyện tập của An (ID: 11) | DONE:{now_ts - 1200}",
        delete=AsyncMock(),
    )
    in_progress_room = SimpleNamespace(
        id=3,
        topic="Phòng thi Thi thử Support của Binh (ID: 12)",
        delete=AsyncMock(),
    )
    normal_channel = SimpleNamespace(
        id=4,
        topic="Kênh chat bình thường",
        delete=AsyncMock(),
    )

    assert extract_room_done_timestamp(expired_room) == now_ts - FINISHED_ROOM_TTL_SECONDS - 10
    assert extract_room_done_timestamp(in_progress_room) is None
    assert extract_room_done_timestamp(normal_channel) is None

    fake_bot = SimpleNamespace(
        guilds=[
            SimpleNamespace(
                text_channels=[expired_room, fresh_done_room, in_progress_room, normal_channel]
            )
        ]
    )
    manager = ExamManager(fake_bot)  # type: ignore[arg-type]
    deleted = await manager.sweep_expired_finished_rooms(now_unix=now_ts)

    assert deleted == 1
    assert expired_room.delete.await_count == 1
    assert fresh_done_room.delete.await_count == 0
    assert in_progress_room.delete.await_count == 0
    assert normal_channel.delete.await_count == 0


@pytest.mark.asyncio
async def test_package_b_command_bank_tiering_and_teachskill_link(tmp_path) -> None:
    import json
    from unittest.mock import patch
    from src.samp_rules import (
        GTA_AE_COMMANDS,
        GTA_AE_SCENARIO_SETTINGS,
        STAFF_TRAP_PATTERNS,
        sample_game_commands,
    )

    assert len(GTA_AE_COMMANDS) >= 100
    cmd_names = {c.command for c in GTA_AE_COMMANDS}
    assert {
        "/skill",
        "/khoanha",
        "/setrentable",
        "/resetupgrades",
        "/sellcredits",
        "/paintcar",
        "/timxesuadien",
        "/xerac",
        "/chatthungdau",
        "/moidoitac",
        "/grabduty",
        "/cuophang",
        "/takegang",
        "/uninvite",
        "/tromxang",
        "/wat",
        "/dat",
    }.issubset(cmd_names)
    assert len(GTA_AE_SCENARIO_SETTINGS) >= 10
    assert len(STAFF_TRAP_PATTERNS) >= 6

    picked_cmds = sample_game_commands(4)
    assert len(picked_cmds) == 4
    assert len({c.command for c in picked_cmds}) == 4

    # M.D tiered scenario 2 must include >= 3 advanced rules
    md_sets = sample_scenario_rule_sets((3, 7), complexity="tiered")
    adv_in_th2 = [r for r in md_sets[1] if r.tier == "advanced"]
    assert len(adv_in_th2) >= 3

    # Verify _generate_exam_content and _grade_exam pass include_skills=True and forward trap_point
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        event_file=tmp_path / "events.json",
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    sup = build_support_exam_config()
    session = ExamSession(
        session_id="pkgb1234",
        user_id=99,
        user_display="Test_Staff",
        thread_id=12345,
        config=sup,
        asked_rules=sample_rules(4),
        scenario_rule_sets=sample_scenario_rule_sets((2, 4), complexity="standard"),
    )
    captured_calls: list[dict] = []

    gen_resp = json.dumps(
        {
            "scenarios": [
                {"index": 1, "text": "TH1", "expected_codes": [r.code for r in session.scenario_rule_sets[0]]},
                {"index": 2, "text": "TH2", "expected_codes": [r.code for r in session.scenario_rule_sets[1]]},
            ],
            "staff_commands": [
                {"index": 1, "question": "Dùng lệnh gì để xem số lần làm job lên level?", "answer_key": "/skill"},
                {"index": 2, "question": "Kick thành viên gang offline dùng lệnh nào?", "answer_key": "/takegang"},
            ],
            "staff_cases": [
                {
                    "case_index": 1,
                    "story": "Member gửi ảnh cắt xén tố cáo đối phương.",
                    "trap_point": "Bẫy kiện cắt bối cảnh — đối phương đã /md hợp lệ.",
                    "questions": [
                        {"label": "a", "question": "A?", "rubric": "Kiểm tra bằng chứng"},
                        {"label": "b", "question": "B?", "rubric": "Phân tích"},
                        {"label": "c", "question": "C?", "rubric": "Xử lý"},
                        {"label": "d", "question": "D?", "rubric": "Nhận diện bẫy cắt bối cảnh"},
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )
    grade_resp = json.dumps(
        {
            "rules": [],
            "scenarios": [],
            "staff_commands": [{"index": 1, "score_ratio": 1.0}, {"index": 2, "score_ratio": 1.0}],
            "staff_cases": [],
            "overall_comment": "OK",
        }
    )

    async def fake_stateless(prompt, **kwargs):
        captured_calls.append({"prompt": prompt, "kwargs": kwargs})
        return gen_resp if len(captured_calls) == 1 else grade_resp

    with patch.object(bot.ai_service, "generate_stateless", side_effect=fake_stateless):
        session.generated_content = await bot.exam_manager._generate_exam_content(session)
        await bot.exam_manager._grade_exam(session)

    assert len(captured_calls) == 2
    assert captured_calls[0]["kwargs"]["include_skills"] is True
    assert captured_calls[0]["kwargs"]["include_knowledge"] is False
    assert captured_calls[1]["kwargs"]["include_skills"] is True
    assert "Bẫy kiện cắt bối cảnh" in captured_calls[1]["prompt"]


def test_format_readable_scenario_text_splits_beats_and_bolds_characters() -> None:
    from src.exam_manager import format_readable_scenario_text

    wall = (
        "Tại khu vực bến cảng GTA-AE, A đang câu cá thì B lái xe tông thẳng vào A gây tử vong vô cớ. "
        "Sau khi ra viện 5 phút sau, A cầm súng chạy thẳng lại bắn gục B mà không có tương tác nào. "
        "Thấy vậy, C xem livestream SA-MP của A biết vị trí của D nên chạy tới đón đầu và dùng /md liên tục."
    )
    formatted = format_readable_scenario_text(wall)
    # Broken into multiple numbered blockquote beats with blank lines between them
    assert "> **[1]**" in formatted
    assert "> **[2]**" in formatted
    assert "\n\n" in formatted
    # Character names A, B, C, D are bolded without corrupting GTA-AE or SA-MP
    assert "**A**" in formatted
    assert "**B**" in formatted
    assert "**C**" in formatted
    assert "**D**" in formatted
    assert "GTA-AE" in formatted
    assert "SA-MP" in formatted
    assert "GTA-**A****E**" not in formatted

    # Dynamic sequential labels (M, N, O, P, Q) are bolded properly too
    mnopq_text = "Tại bến cảng, M gọi N ra hỗ trợ trong khi O lái xe tông P rồi Q bắn trả."
    formatted_mn = format_readable_scenario_text(
        mnopq_text, subject_labels=("M", "N", "O", "P", "Q")
    )
    for ch in ("M", "N", "O", "P", "Q"):
        assert f"**{ch}**" in formatted_mn


@pytest.mark.asyncio
async def test_practice_difficulty_subjects_and_sequential_labels(tmp_path) -> None:
    import json
    from unittest.mock import patch

    from src.exam_manager import PracticeChooserView
    from src.samp_rules import normalize_practice_difficulty, sample_subject_labels

    # Difficulty normalization
    assert normalize_practice_difficulty("Dễ") == "easy"
    assert normalize_practice_difficulty("trung bình") == "medium"
    assert normalize_practice_difficulty("Khó") == "hard"
    with pytest.raises(ValueError):
        normalize_practice_difficulty("sieu_kho")

    # Consecutive alphabetical labels (2..6)
    for n in (2, 3, 4, 5, 6):
        seq = sample_subject_labels(n)
        assert len(seq) == n
        for i in range(len(seq) - 1):
            assert ord(seq[i + 1]) == ord(seq[i]) + 1

    # Easy = strictly 2 subjects (no mixing)
    easy_cfg = build_practice_exam_config(5, 1, 4, difficulty="easy")
    assert easy_cfg.scenario_subject_count == 2
    assert easy_cfg.scenario_complexity == "practice_easy"
    with pytest.raises(ValueError):
        build_practice_exam_config(5, 1, 4, difficulty="easy", subject_count=3)

    # Medium = 3..6 subjects (light mixing)
    med_cfg = build_practice_exam_config(5, 1, 4, difficulty="medium", subject_count=4)
    assert med_cfg.scenario_subject_count == 4
    assert med_cfg.scenario_complexity == "practice_medium"
    with pytest.raises(ValueError):
        build_practice_exam_config(5, 1, 4, difficulty="medium", subject_count=2)

    # Hard = 5..6 subjects (heavy mixing)
    hard_cfg = build_practice_exam_config(5, 1, 5, difficulty="hard", subject_count=6)
    assert hard_cfg.scenario_subject_count == 6
    assert hard_cfg.scenario_complexity == "practice_hard"
    with pytest.raises(ValueError):
        build_practice_exam_config(5, 1, 5, difficulty="hard", subject_count=4)
    with pytest.raises(ValueError):
        build_practice_exam_config(5, 1, 5, difficulty="hard", subject_count=7)

    # PracticeChooserView dynamic dropdown sync
    cfg_bot = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        event_file=tmp_path / "events.json",
    )
    bot = DiscordGeminiBot(config=cfg_bot, ai_service=GeminiChatService(api_key=None))
    view = PracticeChooserView(bot)
    assert view.selected_difficulty == "medium"
    assert view.selected_subjects == 3
    view.set_difficulty("easy")
    assert view.selected_subjects == 2
    assert [opt.value for opt in view.subject_select.options] == ["2"]
    view.set_difficulty("hard")
    assert view.selected_subjects == 5
    assert [opt.value for opt in view.subject_select.options] == ["5", "6"]
    view.set_subject_count(6)
    assert view.selected_subjects == 6

    # Prompt generation includes exact subject labels & heavy mixing instructions
    session = ExamSession(
        session_id="prac555",
        user_id=77,
        user_display="Test_Practice",
        thread_id=55555,
        config=hard_cfg,
        asked_rules=sample_rules(5),
        scenario_rule_sets=sample_scenario_rule_sets((5,), complexity=hard_cfg.scenario_complexity),
        scenario_subject_labels=[("M", "N", "O", "P", "Q", "R")],
    )
    captured_prompt: list[str] = []

    async def fake_gen(prompt: str, **kwargs) -> str:
        captured_prompt.append(prompt)
        return json.dumps(
            {
                "scenarios": [{"index": 1, "text": "M, N, O, P, Q, R...", "expected_codes": []}],
                "staff_commands": [],
                "staff_cases": [],
            }
        )

    with patch.object(bot.ai_service, "generate_exam_json", side_effect=fake_gen):
        await bot.exam_manager._generate_exam_content(session)

    assert len(captured_prompt) == 1
    assert "TRỘN LẪN NHIỀU" in captured_prompt[0]
    assert "M, N, O, P, Q, R" in captured_prompt[0]


