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
    assert sup.rule_seconds == 180
    assert sup.max_rule_points == 1.0
    assert sup.max_scenario_points == 3.0
    assert sup.max_staff_points == 6.0
    assert sup.max_total_points() == 10.0
    assert sup.required_roles == ("helper",)

    adv = build_advisors_exam_config()
    assert adv.num_rules == 6
    assert adv.rule_seconds == 270
    assert adv.max_rule_points == 1.5
    assert adv.max_scenario_points == 3.5
    assert adv.max_staff_points == 5.0
    assert adv.max_total_points() == 10.0
    assert adv.required_roles == ("support",)

    md = build_md_exam_config()
    assert md.num_rules == 20
    assert md.rule_seconds == 900
    assert sum(md.scenario_error_counts) == 10
    assert md.max_total_points(include_staff=False) == 10.0
    assert md.max_total_points(include_staff=True) == 15.0
    assert md.staff_is_optional_reserve is True
    assert md.required_roles == ("support",)


def test_practice_bounds_validation() -> None:
    ok = build_practice_exam_config(MAX_PRACTICE_RULES, MAX_PRACTICE_SCENARIOS, MAX_PRACTICE_ERRORS_PER_SCENARIO)
    assert ok.num_rules == 37
    assert ok.rule_seconds == 37 * 45
    assert ok.scenario_error_counts == (10, 10, 10)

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
    helper = SimpleNamespace(roles=[SimpleNamespace(name="Helper")])
    support = SimpleNamespace(roles=[SimpleNamespace(name="Support")])
    member = SimpleNamespace(roles=[SimpleNamespace(name="Member")])

    assert can_access_exam_mode(helper, ("helper",)) is True
    assert can_access_exam_mode(helper, ("support",)) is False
    assert can_access_exam_mode(support, ("support",)) is True
    assert can_access_exam_mode(member, ("helper",)) is False
    assert can_access_exam_mode(member, ("helper",), is_manager=True) is True
    assert can_access_exam_mode(member, ()) is True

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
