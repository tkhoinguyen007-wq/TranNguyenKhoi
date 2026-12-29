"""Unit tests for real-time Gemini API metrics tracker and `/api` Discord embed."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest

from src.ai_service import GeminiChatService
from src.api_metrics import (
    VN_TZ,
    ApiPingResult,
    GeminiUsageTracker,
    build_api_status_embed,
    extract_usage_tokens,
)
from src.bot import DiscordGeminiBot
from src.config import BotConfig


def test_extract_usage_tokens_handles_interactions_and_usage_metadata() -> None:
    assert extract_usage_tokens(SimpleNamespace(usage=SimpleNamespace(total_tokens=123))) == 123
    assert extract_usage_tokens(
        {"usage": {"total_input_tokens": 40, "total_output_tokens": 15}}
    ) == 55
    assert extract_usage_tokens(
        SimpleNamespace(usage_metadata=SimpleNamespace(total_token_count=88))
    ) == 88
    assert extract_usage_tokens({"usageMetadata": {"totalTokenCount": 77}}) == 77
    assert extract_usage_tokens(None) == 0


def test_tracker_rolling_minute_daily_gmt7_reset_and_cooldown() -> None:
    tracker = GeminiUsageTracker(primary_model="gemini-3.5-flash-lite")
    day1 = datetime(2026, 12, 29, 23, 50, 0, tzinfo=VN_TZ)

    tracker.record_success(
        "gemini-3.5-flash-lite",
        latency_ms=1200.0,
        tokens=500,
        now_vn=day1,
        now_mono=100.0,
    )
    tracker.record_success(
        "gemini-3.5-flash-lite",
        latency_ms=1800.0,
        tokens=700,
        now_vn=day1,
        now_mono=120.0,
    )
    snap = tracker.snapshot(now_vn=day1, now_mono=130.0)
    assert snap.rpm == 2
    assert snap.tpm == 1200
    assert snap.today_requests == 2
    assert snap.today_success == 2
    assert snap.today_tokens == 1200
    assert snap.avg_latency_ms == pytest.approx(1500.0)
    assert snap.on_fallback is False
    assert snap.active_model == "gemini-3.5-flash-lite"

    # After 60s, RPM/TPM drop to 0 while daily totals persist
    snap_later = tracker.snapshot(now_vn=day1, now_mono=200.0)
    assert snap_later.rpm == 0
    assert snap_later.tpm == 0
    assert snap_later.today_requests == 2

    # Primary hits 429 and enters cooldown -> fallback active
    tracker.record_error(
        "gemini-3.5-flash-lite",
        is_rate_limit=True,
        fallback_model="gemini-3.1-flash-lite",
        cooldown_seconds=60.0,
        now_vn=day1,
        now_mono=210.0,
    )
    snap_fb = tracker.snapshot(now_vn=day1, now_mono=220.0)
    assert snap_fb.on_fallback is True
    assert snap_fb.active_model == "gemini-3.1-flash-lite"
    assert snap_fb.today_429_count == 1
    assert snap_fb.recent_429_active is True

    # Past 00:00 GMT+7 next day -> daily counters automatically reset to 0
    day2 = datetime(2026, 12, 30, 0, 1, 0, tzinfo=VN_TZ)
    snap_day2 = tracker.snapshot(now_vn=day2, now_mono=400.0)
    assert snap_day2.today_requests == 0
    assert snap_day2.today_success == 0
    assert snap_day2.today_tokens == 0
    assert snap_day2.today_429_count == 0
    assert snap_day2.on_fallback is False
    assert snap_day2.active_model == "gemini-3.5-flash-lite"


def _embed_text(embed: discord.Embed) -> str:
    parts = [embed.title or "", embed.description or ""]
    for f in embed.fields:
        parts.append(f.name or "")
        parts.append(f.value or "")
    if embed.footer and embed.footer.text:
        parts.append(embed.footer.text)
    return "\n".join(parts)


def test_embed_colors_3_sections_forecast_and_strict_minimal_constraints() -> None:
    now_vn = datetime(2026, 12, 29, 12, 0, 0, tzinfo=VN_TZ)
    ok_ping = ApiPingResult(ok=True, status_code=200, latency_ms=80.0)

    # 1. Green: healthy low usage -> surplus forecast
    tracker_green = GeminiUsageTracker("gemini-3.5-flash-lite")
    tracker_green._window_started_at = now_vn - timedelta(hours=4)
    for i in range(10):
        tracker_green.record_success(
            "gemini-3.5-flash-lite", latency_ms=1500.0, tokens=400, now_vn=now_vn, now_mono=10.0 + i
        )
    embed_green = build_api_status_embed(
        tracker_green.snapshot(now_vn=now_vn, now_mono=100.0),
        ok_ping,
        rpd_limit=500,
        rpm_limit=15,
        tpm_limit=250_000,
        now_vn=now_vn,
    )
    assert embed_green.color == discord.Color.green()
    assert len(embed_green.fields) == 3
    text_green = _embed_text(embed_green)
    assert "gemini-3.5-flash-lite" in text_green
    assert "~1.5 giây/câu" in text_green
    assert "4,000" in text_green
    assert "~400 token/lượt" in text_green
    assert "dư sức dùng tới hết ngày" in text_green.lower()

    # Forbidden items must NEVER appear
    lower_text = text_green.lower()
    for forbidden in ("aq.ab8", "aistudio", "free tier", "paid", "timeout", "cooldown", "check_all", "context", "header"):
        assert forbidden not in lower_text

    # 2. Yellow: running fallback model
    tracker_yellow = GeminiUsageTracker("gemini-3.5-flash-lite")
    tracker_yellow.record_error(
        "gemini-3.5-flash-lite",
        is_rate_limit=False,
        fallback_model="gemini-3.1-flash-lite",
        cooldown_seconds=60.0,
        now_vn=now_vn,
        now_mono=50.0,
    )
    embed_yellow = build_api_status_embed(
        tracker_yellow.snapshot(now_vn=now_vn, now_mono=60.0),
        ok_ping,
        display_primary_model="Gemini Helium",
        display_fallback_model="Gemini 3.5 Flash",
        now_vn=now_vn,
    )
    assert embed_yellow.color == discord.Color.gold()
    assert "Gemini 3.5 Flash" in embed_yellow.fields[0].value
    assert "dự phòng" in embed_yellow.fields[0].value.lower()

    embed_primary_alias = build_api_status_embed(
        tracker_green.snapshot(now_vn=now_vn, now_mono=100.0),
        ok_ping,
        display_primary_model="Gemini Helium",
        display_fallback_model="Gemini 3.5 Flash",
        now_vn=now_vn,
    )
    assert "Gemini Helium" in embed_primary_alias.fields[0].value

    # 3. Orange: >= 80% RPD and high burn rate -> ETA forecast
    tracker_orange = GeminiUsageTracker("gemini-3.5-flash-lite")
    tracker_orange._day_key = now_vn.strftime("%Y-%m-%d")
    tracker_orange._window_started_at = now_vn - timedelta(hours=2)
    tracker_orange._today_requests = 410
    tracker_orange._today_success = 410
    tracker_orange._today_tokens = 205_000
    embed_orange = build_api_status_embed(
        tracker_orange.snapshot(now_vn=now_vn, now_mono=200.0),
        ok_ping,
        rpd_limit=500,
        now_vn=now_vn,
    )
    assert embed_orange.color == discord.Color.orange()
    assert "82%" in embed_orange.fields[1].value
    assert "ước tính còn khoảng" in embed_orange.fields[2].value.lower()

    # 4. Red: 429 rate limited
    ping_429 = ApiPingResult(ok=False, status_code=429, latency_ms=90.0, is_rate_limited=True)
    embed_red = build_api_status_embed(
        tracker_green.snapshot(now_vn=now_vn, now_mono=100.0),
        ping_429,
        now_vn=now_vn,
    )
    assert embed_red.color == discord.Color.red()
    assert "~1 phút" in embed_red.fields[2].value


@pytest.mark.asyncio
async def test_api_permissions_and_text_command_handling() -> None:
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
    bot._register_commands()
    assert "api" in {cmd.name for cmd in bot.tree.get_commands()}

    leader = SimpleNamespace(
        id=1, name="boss", roles=[SimpleNamespace(name="Ban Lãnh Đạo")], bot=False
    )
    member = SimpleNamespace(
        id=2, name="player", roles=[SimpleNamespace(name="Member")], bot=False
    )
    assert bot.is_api_manager(leader) is True
    assert bot.is_api_manager(member) is False

    # Unauthorized text !api gets denied without calling AI
    msg_denied = SimpleNamespace(
        author=member,
        content="!api",
        channel=SimpleNamespace(id=1573406966771097700),
        reply=AsyncMock(),
    )
    await bot.on_message(msg_denied)  # type: ignore[arg-type]
    assert msg_denied.reply.await_count == 1
    assert "không có quyền" in msg_denied.reply.call_args.args[0].lower()

    # Authorized text /api replies with the 3-field Embed
    class DummyTyping:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    msg_ok = SimpleNamespace(
        author=leader,
        content="/api",
        channel=SimpleNamespace(id=1573406966771097700, typing=lambda: DummyTyping()),
        reply=AsyncMock(),
    )
    await bot.on_message(msg_ok)  # type: ignore[arg-type]
    assert msg_ok.reply.await_count == 1
    sent_embed = msg_ok.reply.call_args.kwargs["embed"]
    assert isinstance(sent_embed, discord.Embed)
    assert len(sent_embed.fields) == 3


def test_tracker_persists_today_across_restart_and_ignores_stale_day(tmp_path) -> None:
    usage_file = tmp_path / "api_usage.json"
    today = datetime(2026, 12, 29, 15, 0, 0, tzinfo=VN_TZ)

    t1 = GeminiUsageTracker("gemini-3.5-flash-lite", file_path=usage_file)
    t1.record_success(
        "gemini-3.5-flash-lite", latency_ms=1100.0, tokens=950, now_vn=today, now_mono=10.0
    )
    t1.record_success(
        "gemini-3.5-flash-lite", latency_ms=1300.0, tokens=1050, now_vn=today, now_mono=20.0
    )

    # Simulate restart on the SAME GMT+7 day -> counters survive!
    t2 = GeminiUsageTracker("gemini-3.5-flash-lite", file_path=usage_file)
    t2.load_local(now_vn=today)
    snap_same = t2.snapshot(now_vn=today, now_mono=50.0)
    assert snap_same.today_requests == 2
    assert snap_same.today_success == 2
    assert snap_same.today_tokens == 2000
    assert snap_same.avg_latency_ms == pytest.approx(1200.0)

    # Simulate restart on the NEXT GMT+7 day -> stale yesterday data is ignored!
    tomorrow = datetime(2026, 12, 30, 0, 5, 0, tzinfo=VN_TZ)
    t3 = GeminiUsageTracker("gemini-3.5-flash-lite", file_path=usage_file)
    assert t3.load_local(now_vn=tomorrow) is False
    snap_next = t3.snapshot(now_vn=tomorrow, now_mono=100.0)
    assert snap_next.today_requests == 0
    assert snap_next.today_tokens == 0
