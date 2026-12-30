"""Unit tests for `/chamdiem` channel transcript scanning and exam grading."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import discord
import pytest

from src.bot import DiscordGeminiBot
from src.config import BotConfig
from src.exam_grader import (
    CHAMDIEM_RESULT_MARKER,
    build_channel_transcript,
    compute_channel_grading_result,
    format_channel_grading_embeds,
    grade_channel_conversation,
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


def _make_msg(
    author_id: int,
    name: str,
    content: str = "",
    *,
    bot: bool = False,
    embeds: list[Any] | None = None,
    attachments: list[Any] | None = None,
    is_mgr: bool = False,
) -> SimpleNamespace:
    author = SimpleNamespace(
        id=author_id,
        name=name,
        display_name=name,
        bot=bot,
        _is_mgr=is_mgr,
    )
    return SimpleNamespace(
        author=author,
        content=content,
        embeds=embeds or [],
        attachments=attachments or [],
        created_at=datetime(2026, 12, 30, 10, 0, 0, tzinfo=timezone.utc),
    )


def test_build_channel_transcript_skips_banners_and_tags_roles() -> None:
    welcome_msg = _make_msg(
        999,
        "GTA-AE.PRO",
        "<@101>",
        bot=True,
        embeds=[discord.Embed(title="PHÒNG THI", description="Chào bạn...")],
    )
    prev_grade_msg = _make_msg(
        999,
        "GTA-AE.PRO",
        "",
        bot=True,
        embeds=[discord.Embed(title=f"{CHAMDIEM_RESULT_MARKER} — ThiSinh", description="Cũ")],
    )
    q_msg = _make_msg(
        1,
        "Manager_Khoi",
        "Phần 1: Nêu luật CR, DM, MG, RK (4 câu)",
        is_mgr=True,
    )
    a_msg = _make_msg(
        101,
        "Nguyen_Van_A",
        "1. CR - Car Ramming: dùng xe tông người vô cớ\n2. DM - Deathmatching: bắn giết không có RP",
    )

    transcript, count = build_channel_transcript(
        [welcome_msg, prev_grade_msg, q_msg, a_msg],
        candidate_id=101,
        is_manager_fn=lambda u: bool(getattr(u, "_is_mgr", False)),
    )
    assert count == 2
    assert "PHÒNG THI" not in transcript
    assert CHAMDIEM_RESULT_MARKER not in transcript
    assert "[QUẢN LÍ / GIÁM KHẢO] Manager_Khoi:" in transcript
    assert "[THÍ SINH] Nguyen_Van_A:" in transcript


def test_compute_channel_grading_result_clamps_sums_and_enforces_support_cap() -> None:
    raw = {
        "detected_mode": "Support STAFF",
        "candidate_name": "Nguyen_Van_A",
        "examiner_name": "Manager_Khoi",
        "parts": [
            {
                "part_title": "PHẦN 1: LUẬT SA-MP",
                "part_type": "rules",
                "no_english_provided": True,
                "items": [
                    {"label": "CR", "score": 0.25, "max_score": 0.25, "note": "Đúng định nghĩa"},
                    {"label": "DM", "score": 0.25, "max_score": 0.25, "note": "Đúng định nghĩa"},
                    {"label": "MG", "score": 0.25, "max_score": 0.25, "note": "Đúng định nghĩa"},
                    {"label": "RK", "score": 0.99, "max_score": 0.25, "note": "Clamped to 0.25 then capped"},
                ],
            },
            {
                "part_title": "PHẦN 2: TÌNH HUỐNG LUẬT SA-MP",
                "part_type": "scenarios",
                "items": [
                    {
                        "label": "Tình huống 1",
                        "score": 1.0,
                        "max_score": 1.5,
                        "matched": ["DM", "MG"],
                        "missing": ["RK"],
                        "note": "Thiếu RK",
                    }
                ],
            },
            {
                "part_title": "PHẦN 3: NGHIỆP VỤ STAFF",
                "part_type": "staff",
                "items": [
                    {"label": "Câu lệnh 1", "score": 0.5, "max_score": 0.5, "note": "Đúng /hdeposit"},
                    {"label": "Ý d (gài bẫy)", "score": -1.0, "max_score": 2.0, "note": "Dính bẫy"},
                ],
            },
        ],
        "overall_comment": "Nắm tốt định nghĩa luật nhưng cần bổ sung tên tiếng Anh và tránh dính bẫy.",
    }

    res = compute_channel_grading_result(raw, requested_mode="support", scanned_messages=18)
    # Part 1 capped at 0.75 because no_english_provided=True in Support mode
    assert res.parts[0].score == 0.75
    assert res.parts[0].max_score == 1.0
    assert res.parts[1].score == 1.0
    assert res.parts[1].max_score == 1.5
    # Negative score clamped to 0.0
    assert res.parts[2].items[1].score == 0.0
    assert res.parts[2].score == 0.5
    assert res.parts[2].max_score == 2.5
    assert res.total_score == 2.25
    assert res.total_max == 5.0

    embeds = format_channel_grading_embeds(res)
    assert len(embeds) == 1
    assert embeds[0].color == discord.Color.red()  # 2.25 / 5.0 = 45% < 50%
    desc = embeds[0].description or ""
    assert "2.25 / 5.00 điểm" in desc
    assert "Đúng: DM, MG" in desc
    assert "Thiếu: RK" in desc
    assert "0.75đ" in desc


@pytest.mark.asyncio
async def test_grade_channel_conversation_end_to_end_and_command_registered(tmp_path) -> None:
    bot = DiscordGeminiBot(_make_config(tmp_path))
    bot._register_commands()
    assert "chamdiem" in {cmd.name for cmd in bot.tree.get_commands()}

    await bot.command_store.upsert_many(
        [("/suaxevip", "Gọi thợ sửa xe VIP")],
        author="khoi",
        category="job",
    )

    msgs = [
        _make_msg(1, "Manager_Khoi", "Câu 1: Nêu luật CR. Câu 2: Lệnh gọi thợ sửa xe VIP là gì?", is_mgr=True),
        _make_msg(202, "Candidate_B", "1. CR (Car Ramming): Dùng xe tông người khác vô cớ.\n2. /suaxevip"),
    ]

    async def _history(limit: int = 200, oldest_first: bool = True):
        for m in msgs:
            yield m

    channel = SimpleNamespace(
        id=999111,
        topic="TICKET | Phòng thi | Chủ phòng: Candidate_B (ID: 202) | CREATED:1700000000",
        history=_history,
    )

    captured_prompt: list[str] = []

    async def _fake_stateless(prompt: str, **kwargs) -> str:
        captured_prompt.append(prompt)
        assert kwargs.get("include_knowledge") is False
        assert kwargs.get("include_skills") is True
        return json.dumps(
            {
                "detected_mode": "Tự do",
                "candidate_name": "Candidate_B",
                "examiner_name": "Manager_Khoi",
                "parts": [
                    {
                        "part_title": "PHẦN 1: LUẬT SA-MP",
                        "part_type": "rules",
                        "items": [
                            {
                                "label": "CR",
                                "score": 0.25,
                                "max_score": 0.25,
                                "status": "full",
                                "note": "Đúng cả tên tiếng Anh và định nghĩa.",
                            }
                        ],
                    },
                    {
                        "part_title": "PHẦN 3: NGHIỆP VỤ STAFF",
                        "part_type": "staff",
                        "items": [
                            {
                                "label": "Câu lệnh 1",
                                "score": 0.5,
                                "max_score": 0.5,
                                "status": "full",
                                "note": "Đúng lệnh /suaxevip.",
                            }
                        ],
                    },
                ],
                "overall_comment": "Làm bài đầy đủ và chính xác.",
            }
        )

    bot.ai_service.generate_stateless = AsyncMock(side_effect=_fake_stateless)  # type: ignore[method-assign]

    result = await grade_channel_conversation(bot, channel, requested_mode="auto")
    assert result.total_score == 0.75
    assert result.total_max == 0.75
    assert result.scanned_messages == 2
    assert "/suaxevip" in captured_prompt[0]
    assert "Car Ramming" in captured_prompt[0]
    assert "[THÍ SINH] Candidate_B:" in captured_prompt[0]

    embeds = format_channel_grading_embeds(result)
    assert embeds[0].color == discord.Color.green()

    # Empty channel raises ValueError cleanly
    async def _empty_history(limit: int = 200, oldest_first: bool = True):
        if False:
            yield None

    with pytest.raises(ValueError, match="chưa có đủ đoạn chat"):
        await grade_channel_conversation(bot, SimpleNamespace(id=1, topic="", history=_empty_history))
