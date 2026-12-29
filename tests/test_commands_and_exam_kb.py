"""Tests for GameCommandStore (/themlenh, /dslenh, /xoalenh) and safe /teach -> /thithu filtering."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.ai_service import GeminiChatService
from src.bot import DiscordGeminiBot
from src.config import BotConfig
from src.exam_manager import ExamSession
from src.knowledge import (
    GameCommandStore,
    KnowledgeEntry,
    KnowledgeStore,
    SkillStore,
    is_exam_safe_knowledge,
    normalize_command_key,
    parse_command_lines,
)
from src.samp_rules import (
    GTA_AE_COMMANDS,
    GtaAeCommand,
    build_support_exam_config,
    sample_game_commands,
    sample_rules,
    sample_scenario_rule_sets,
)


def _make_config(tmp_path) -> BotConfig:
    return BotConfig(
        discord_token="test-token",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Base instruction",
        guild_id=None,
        port=8080,
        knowledge_file=tmp_path / "knowledge.json",
        skill_file=tmp_path / "skills.json",
        command_file=tmp_path / "commands.json",
        event_file=tmp_path / "events.json",
        api_usage_file=tmp_path / "api_usage.json",
    )


def test_parse_command_lines_supports_multiple_formats() -> None:
    raw = """
    Rin 5/11/26, 12:09
    - /binvite : mời vào biz
    * /bouninvite - đuổi khỏi biz
    1. `/dt [slot]` — tắt từng toy theo slot
    /testA : công dụng A; /testB : công dụng B
    dòng bình luận không phải lệnh
    """
    parsed = parse_command_lines(raw)
    assert parsed == [
        ("/binvite", "mời vào biz"),
        ("/bouninvite", "đuổi khỏi biz"),
        ("/dt [slot]", "tắt từng toy theo slot"),
        ("/testA", "công dụng A"),
        ("/testB", "công dụng B"),
    ]


def test_normalize_command_key_handles_placeholders_and_subcommands() -> None:
    assert normalize_command_key("/dt [slot]") == "/dt"
    assert normalize_command_key("dt") == "/dt"
    assert normalize_command_key("/sdt <id>") == "/sdt"
    assert normalize_command_key("/closet add") == "/closet add"
    assert normalize_command_key("/nangcap armor") == "/nangcap armor"


def test_exam_safe_knowledge_filter_blocks_internal_rules_and_keeps_samp_cp() -> None:
    safe_samp_cp = KnowledgeEntry(
        id=1,
        content="Luật CP (Car Parking): Đỗ xe đè lên người chơi khác gây mất máu.",
        author="admin",
        created_at="now",
        scope="all",
    )
    safe_job = KnowledgeEntry(
        id=2,
        content="Job Giao Hàng Mới: nhận tại cảng LS, mỗi chuyến 15k SAD.",
        author="admin",
        created_at="now",
        scope="all",
    )
    blocked_chat_scope = KnowledgeEntry(
        id=3,
        content="Thông báo họp STAFF tối thứ 7 lúc 20h.",
        author="admin",
        created_at="now",
        scope="chat",
    )
    blocked_staff_s = KnowledgeEntry(
        id=4,
        content="Nội quy STAFF S01: không được tự ý bỏ trực khi chưa xin phép, vi phạm trừ CP.",
        author="admin",
        created_at="now",
        scope="all",
    )
    blocked_help_report = KnowledgeEntry(
        id=5,
        content="Bảng tổng hợp số help tích lũy tháng 12 của đội ngũ.",
        author="STAFF BOT#3766",
        created_at="now",
        key="staff_help_report_monthly",
        scope="all",
    )
    blocked_bkd = KnowledgeEntry(
        id=6,
        content="Quy định xét kỷ luật BKD và checkpoint cho đội ngũ.",
        author="admin",
        created_at="now",
        scope="all",
    )

    assert is_exam_safe_knowledge(safe_samp_cp) is True
    assert is_exam_safe_knowledge(safe_job) is True
    assert is_exam_safe_knowledge(blocked_chat_scope) is False
    assert is_exam_safe_knowledge(blocked_staff_s) is False
    assert is_exam_safe_knowledge(blocked_help_report) is False
    assert is_exam_safe_knowledge(blocked_bkd) is False


@pytest.mark.asyncio
async def test_knowledge_store_exam_section_respects_budget_scope_and_keywords(tmp_path) -> None:
    store = KnowledgeStore(file_path=tmp_path / "kb.json")
    await store.add("Thông báo nội bộ không cho vào thi thử.", author="khoi", scope="chat")
    await store.add("Quy định S12 trừ CP nếu đi trễ.", author="khoi", scope="all")
    await store.upsert(
        "staff_help_report_total",
        "Nguyen_Van_A: 120 help",
        author="STAFF BOT#3766",
    )
    await store.add("Job Cứu Hộ Biển: dùng /cuuhobien để nhận tàu cứu hộ.", author="khoi", scope="all")
    for i in range(12):
        await store.add(f"Hướng dẫn hệ thống phụ #{i}: " + ("chi tiết game " * 40), author="khoi", scope="all")

    # Full AI chat prompt still contains everything
    full_chat = store.build_prompt_section()
    assert "Thông báo nội bộ" in full_chat
    assert "Nguyen_Van_A: 120 help" in full_chat

    # Exam section excludes chat-only, S12/CP, and help reports, prioritizes keyword match, and stays under budget
    exam_block = store.build_exam_prompt_section(max_chars=1800, keywords=["/cuuhobien", "biển"])
    assert len(exam_block) <= 1800
    assert "/cuuhobien" in exam_block
    assert "Thông báo nội bộ" not in exam_block
    assert "S12" not in exam_block
    assert "Nguyen_Van_A" not in exam_block

    # Legacy JSON without "scope" loads cleanly as "all"
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "next_id": 2,
                "entries": [
                    {"id": 1, "content": "Job Nấu Ăn mới ở San Fierro", "author": "khoi", "created_at": "old"}
                ],
            }
        ),
        encoding="utf-8",
    )
    legacy_store = KnowledgeStore(file_path=legacy_path)
    assert legacy_store.list_entries()[0].scope == "all"
    assert "Job Nấu Ăn" in legacy_store.build_exam_prompt_section()


@pytest.mark.asyncio
async def test_game_command_store_lifecycle_merge_override_and_disable(tmp_path) -> None:
    path = tmp_path / "commands.json"
    store = GameCommandStore(file_path=path)

    # Add new command + override built-in /dt [slot]
    added, updated = await store.upsert_many(
        [
            ("/cuuhobien", "Nhận nhiệm vụ Job Cứu hộ biển"),
            ("/dt [slot]", "Tắt toy theo slot (bản cập nhật mới)"),
        ],
        author="khoi",
        category="job",
        base_commands=GTA_AE_COMMANDS,
    )
    assert [c.command for c in added] == ["/cuuhobien"]
    assert [c.command for c in updated] == ["/dt [slot]"]

    # Reload from disk and verify merge
    reloaded = GameCommandStore(file_path=path)
    merged = reloaded.merged_commands(GTA_AE_COMMANDS)
    merged_map = {normalize_command_key(c.command): c for c in merged}
    assert "/cuuhobien" in merged_map
    assert merged_map["/dt"].meaning == "Tắt toy theo slot (bản cập nhật mới)"

    # Removing an overridden built-in reverts to built-in; removing again disables built-in
    status1, _ = await reloaded.remove_command("/dt", base_commands=GTA_AE_COMMANDS)
    assert status1 == "reverted_builtin"
    merged_after_revert = {normalize_command_key(c.command): c for c in reloaded.merged_commands(GTA_AE_COMMANDS)}
    assert "Tắt từng toy" in merged_after_revert["/dt"].meaning

    status2, _ = await reloaded.remove_command("dt", base_commands=GTA_AE_COMMANDS)
    assert status2 == "disabled_builtin"
    merged_after_disable = {normalize_command_key(c.command): c for c in reloaded.merged_commands(GTA_AE_COMMANDS)}
    assert "/dt" not in merged_after_disable

    # Removing a custom-only command deletes it permanently
    status3, _ = await reloaded.remove_command("/cuuhobien", base_commands=GTA_AE_COMMANDS)
    assert status3 == "deleted_custom"
    assert all(normalize_command_key(c.command) != "/cuuhobien" for c in reloaded.merged_commands(GTA_AE_COMMANDS))

    # sample_game_commands accepts custom merged pool
    tiny_pool = [GtaAeCommand("/onlycmd", "Lệnh duy nhất", "custom")]
    assert sample_game_commands(1, commands=tiny_pool) == tiny_pool


def test_ai_service_system_instruction_precedence_knowledge_commands_skills() -> None:
    svc = GeminiChatService(
        api_key=None,
        system_instruction="BASE",
        knowledge_provider=lambda: "[KNOWLEDGE]",
        command_provider=lambda: "[COMMANDS]",
        skill_provider=lambda: "[SKILLS]",
    )
    eff = svc._effective_system_instruction()
    assert eff.index("BASE") < eff.index("[KNOWLEDGE]") < eff.index("[COMMANDS]") < eff.index("[SKILLS]")


@pytest.mark.asyncio
async def test_bot_game_commands_teach_scope_and_exam_integration(tmp_path) -> None:
    config = _make_config(tmp_path)
    bot = DiscordGeminiBot(config)
    bot._register_commands()

    # Verify slash commands are registered
    tree_names = {cmd.name for cmd in bot.tree.get_commands()}
    assert {"themlenh", "dslenh", "xoalenh", "teach"}.issubset(tree_names)

    # 1. Add game command via bot action -> resets sessions and appears in AI chat + merged list
    bot.ai_service._sessions["ch:1"] = "old-session"
    add_reply = await bot._execute_game_command_action(
        "add",
        "/suaxemoi : Gọi thợ sửa xe lưu động ở GTA-AE",
        author="_ngkhoi.9999",
        category="job",
    )
    assert "/suaxemoi" in add_reply
    assert bot.ai_service.active_session_count() == 0
    assert "/suaxemoi" in bot.ai_service._effective_system_instruction()

    # 2. Search via /dslenh bo_loc
    search_reply = await bot._execute_game_command_action("list", "suaxemoi", author="_ngkhoi.9999")
    assert "/suaxemoi" in search_reply

    # 3. Add /teach entries with both scopes
    res_all = await bot._execute_knowledge_command(
        "add",
        "Hệ thống VIP mới cho phép dùng /suaxemoi miễn phí.",
        author="_ngkhoi.9999",
        scope="all",
    )
    res_chat = await bot._execute_knowledge_command(
        "add",
        "Lịch trực nội bộ tối chủ nhật của ban lãnh đạo.",
        author="_ngkhoi.9999",
        scope="chat",
    )
    assert "Chat AI + Thi thử" in res_all
    assert "Chỉ Chat AI" in res_chat
    list_reply = await bot._execute_knowledge_command("list", "", author="_ngkhoi.9999")
    assert "`[Chỉ Chat]`" in list_reply

    # 4. Exam generation & grading receive filtered /teach context (and NOT chat-only entry)
    captured_prompts: list[str] = []

    async def fake_generate_stateless(prompt: str, **kwargs) -> str:
        captured_prompts.append(prompt)
        if len(captured_prompts) == 1:
            return json.dumps(
                {
                    "scenarios": [
                        {"index": 1, "text": "A và B tại bến cảng...", "expected_codes": ["DM", "MG"]},
                        {"index": 2, "text": "C và D tại bệnh viện...", "expected_codes": ["CR", "RK", "SK", "BH"]},
                    ],
                    "staff_commands": [
                        {"index": 1, "question": "Dùng lệnh gì để gọi thợ sửa xe?", "answer_key": "/suaxemoi"},
                        {"index": 2, "question": "Lệnh /khoanha dùng làm gì?", "answer_key": "Khóa/mở khóa cửa nhà"},
                    ],
                    "staff_cases": [
                        {
                            "case_index": 1,
                            "story": "Tình huống thực tế...",
                            "trap_point": "Bẫy cắt bối cảnh",
                            "questions": [
                                {"label": "a", "question": "Hỏi a", "rubric": "Đạt a"},
                                {"label": "b", "question": "Hỏi b", "rubric": "Đạt b"},
                                {"label": "c", "question": "Hỏi c", "rubric": "Đạt c"},
                                {"label": "d", "question": "Hỏi d", "rubric": "Đạt d"},
                            ],
                        }
                    ],
                }
            )
        return json.dumps(
            {
                "rules": [],
                "scenarios": [],
                "staff_commands": [
                    {"index": 1, "score_ratio": 1.0, "note": "Đúng"},
                    {"index": 2, "score_ratio": 1.0, "note": "Đúng"},
                ],
                "staff_cases": [
                    {
                        "case_index": 1,
                        "sub_scores": [
                            {"label": "a", "score_ratio": 1.0, "note": "Tốt"},
                            {"label": "b", "score_ratio": 1.0, "note": "Tốt"},
                            {"label": "c", "score_ratio": 1.0, "note": "Tốt"},
                            {"label": "d", "score_ratio": 1.0, "note": "Tốt"},
                        ],
                    }
                ],
                "overall_comment": "Tốt",
            }
        )

    bot.ai_service.generate_stateless = AsyncMock(side_effect=fake_generate_stateless)  # type: ignore[method-assign]

    cfg = build_support_exam_config()
    session = ExamSession(
        session_id="test1234",
        user_id=123,
        user_display="Test_User",
        thread_id=456,
        config=cfg,
        asked_rules=sample_rules(cfg.num_rules),
        scenario_rule_sets=sample_scenario_rule_sets(cfg.scenario_error_counts, complexity=cfg.scenario_complexity),
    )
    gen = await bot.exam_manager._generate_exam_content(session)
    session.generated_content = gen
    await bot.exam_manager._grade_exam(session)

    assert len(captured_prompts) == 2
    for prompt_text in captured_prompts:
        assert "Hệ thống VIP mới cho phép dùng /suaxemoi miễn phí." in prompt_text
        assert "Lịch trực nội bộ tối chủ nhật" not in prompt_text

    # 5. Image/freeform extraction fallback on /themlenh
    bot.ai_service._client = SimpleNamespace()  # mark configured for test
    bot.ai_service.extract_commands_from_source = AsyncMock(  # type: ignore[method-assign]
        return_value="/lenhmoi1 : mô tả 1\n/lenhmoi2 : mô tả 2"
    )
    extract_reply = await bot._execute_game_command_action(
        "add",
        "văn bản tự do không có dấu hai chấm",
        author="_ngkhoi.9999",
    )
    assert "/lenhmoi1" in extract_reply
    assert "/lenhmoi2" in extract_reply
