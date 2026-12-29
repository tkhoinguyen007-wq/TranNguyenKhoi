"""Thread-safe real-time Gemini API usage tracker, health ping, and Discord embed builder."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp
import discord


logger = logging.getLogger(__name__)
VN_TZ = timezone(timedelta(hours=7))
MODEL_PING_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}"
API_USAGE_GIST_FILENAME = "discord_bot_api_usage.json"
GIST_API_URL = "https://api.github.com/gists/{gist_id}"
CLOUD_SAVE_DEBOUNCE_SECONDS = 20.0
RECENT_429_WINDOW_SECONDS = 60.0
DEFAULT_COOLDOWN_SECONDS = 60.0


def extract_usage_tokens(obj: Any) -> int:
    """Safely extract total token count from Gemini Interactions or usageMetadata objects."""
    if obj is None:
        return 0

    def _get(target: Any, *keys: str) -> Any:
        for key in keys:
            if isinstance(target, dict) and key in target:
                val = target[key]
                if val is not None:
                    return val
            elif hasattr(target, key):
                val = getattr(target, key)
                if val is not None:
                    return val
        return None

    usage = _get(obj, "usage", "usage_metadata", "usageMetadata") or obj
    total = _get(usage, "total_tokens", "total_token_count", "totalTokenCount")
    if total is not None:
        try:
            return max(0, int(total))
        except (TypeError, ValueError):
            pass

    inp = _get(usage, "total_input_tokens", "prompt_token_count", "promptTokenCount") or 0
    out = _get(usage, "total_output_tokens", "candidates_token_count", "candidatesTokenCount") or 0
    thought = _get(usage, "total_thought_tokens", "thoughts_token_count", "thoughtsTokenCount") or 0
    try:
        return max(0, int(inp) + int(out) + int(thought))
    except (TypeError, ValueError):
        return 0


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an exception indicates a Gemini HTTP 429 / RESOURCE_EXHAUSTED error."""
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if val == 429 or str(val) == "429":
            return True
    text = str(exc).upper()
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "RATE_LIMIT" in text


@dataclass(frozen=True)
class ApiUsageSnapshot:
    """Immutable snapshot of tracked Gemini API runtime statistics."""

    primary_model: str
    active_model: str
    on_fallback: bool
    rpm: int
    tpm: int
    today_requests: int
    today_success: int
    today_tokens: int
    today_429_count: int
    recent_429_active: bool
    avg_latency_ms: float | None
    day_key: str
    window_started_at: datetime


@dataclass(frozen=True)
class ApiPingResult:
    """Result of a lightweight metadata GET ping to the active Gemini model."""

    ok: bool
    status_code: int | None
    latency_ms: float | None
    is_rate_limited: bool = False
    error_kind: str | None = None


class GeminiUsageTracker:
    """Thread-safe tracker for Gemini API RPM, TPM, daily GMT+7 RPD/tokens, latency, and cooldown.

    Persists only the current GMT+7 day's counters to local JSON and optionally to a tiny
    (~250 byte) file `discord_bot_api_usage.json` in the shared GitHub Gist so restarts/deploys
    never wipe today's `/api` statistics.
    """

    def __init__(
        self,
        primary_model: str,
        *,
        file_path: Path | str | None = None,
        gist_id: str | None = None,
        github_token: str | None = None,
        cloud_debounce_seconds: float = CLOUD_SAVE_DEBOUNCE_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self._primary_model = primary_model
        self._active_model = primary_model
        self.file_path = Path(file_path) if file_path is not None else None
        raw_gist = gist_id.strip().rstrip("/") if gist_id else ""
        self.gist_id = raw_gist.split("/")[-1] if raw_gist else None
        self.github_token = github_token.strip() if github_token else None
        self._cloud_debounce_seconds = max(0.0, float(cloud_debounce_seconds))
        self._dirty = False
        self._flush_task: asyncio.Task[Any] | None = None
        self.last_cloud_error: str | None = None

        now_vn = datetime.now(VN_TZ)
        self._day_key = now_vn.strftime("%Y-%m-%d")
        self._window_started_at = now_vn

        self._minute_events: deque[tuple[float, int]] = deque()
        self._recent_latencies_ms: deque[float] = deque(maxlen=20)
        self._today_requests = 0
        self._today_success = 0
        self._today_tokens = 0
        self._today_429_count = 0
        self._recent_429_at: float | None = None
        self._primary_cooldown_until: float = 0.0

        self.load_local()

    @property
    def cloud_backup_enabled(self) -> bool:
        return bool(self.gist_id and self.github_token)

    def _serialize_locked(self) -> dict[str, Any]:
        return {
            "day_key": self._day_key,
            "today_requests": self._today_requests,
            "today_success": self._today_success,
            "today_tokens": self._today_tokens,
            "today_429_count": self._today_429_count,
            "recent_latencies_ms": [round(x, 1) for x in self._recent_latencies_ms],
            "window_started_at": self._window_started_at.isoformat(),
        }

    def _deserialize_locked(self, raw: dict[str, Any], *, now_vn: datetime | None = None) -> bool:
        dt = datetime.now(VN_TZ) if now_vn is None else now_vn.astimezone(VN_TZ)
        today_key = dt.strftime("%Y-%m-%d")
        if str(raw.get("day_key", "")).strip() != today_key:
            return False

        self._day_key = today_key
        self._today_requests = max(self._today_requests, int(raw.get("today_requests", 0) or 0))
        self._today_success = max(self._today_success, int(raw.get("today_success", 0) or 0))
        self._today_tokens = max(self._today_tokens, int(raw.get("today_tokens", 0) or 0))
        self._today_429_count = max(self._today_429_count, int(raw.get("today_429_count", 0) or 0))

        latencies = raw.get("recent_latencies_ms") or []
        if isinstance(latencies, list) and latencies and not self._recent_latencies_ms:
            for item in latencies[-20:]:
                try:
                    self._recent_latencies_ms.append(max(0.0, float(item)))
                except (TypeError, ValueError):
                    pass

        raw_start = raw.get("window_started_at")
        if isinstance(raw_start, str) and raw_start.strip():
            try:
                parsed_start = datetime.fromisoformat(raw_start).astimezone(VN_TZ)
                if parsed_start.strftime("%Y-%m-%d") == today_key and parsed_start < self._window_started_at:
                    self._window_started_at = parsed_start
            except ValueError:
                pass
        return True

    def _save_local_payload(self, payload: dict[str, Any]) -> None:
        if self.file_path is None:
            return
        try:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            self.file_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            logger.warning("Failed to write local API usage file %s", self.file_path, exc_info=True)

    def load_local(self, *, now_vn: datetime | None = None) -> bool:
        """Load today's saved counters from local JSON if it exists and matches today (GMT+7)."""
        if self.file_path is None or not self.file_path.exists():
            return False
        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Failed to read local API usage file %s", self.file_path, exc_info=True)
            return False
        if not isinstance(raw, dict):
            return False
        with self._lock:
            return self._deserialize_locked(raw, now_vn=now_vn)

    async def async_load(self) -> None:
        """Load local state and pull today's counters from GitHub Gist if configured."""
        self.load_local()
        if not self.cloud_backup_enabled:
            return

        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "discord-gemini-bot",
        }
        url = GIST_API_URL.format(gist_id=self.gist_id)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)
                ) as resp:
                    if resp.status != 200:
                        self.last_cloud_error = f"HTTP {resp.status}"
                        logger.warning("GitHub Gist API usage load returned HTTP %s", resp.status)
                        return
                    data = await resp.json()
                    self.last_cloud_error = None
        except Exception as exc:
            self.last_cloud_error = type(exc).__name__
            logger.warning("Failed to pull API usage from GitHub Gist", exc_info=True)
            return

        files = data.get("files") or {}
        file_obj = files.get(API_USAGE_GIST_FILENAME)
        if not file_obj or not file_obj.get("content"):
            return

        try:
            remote_data = json.loads(file_obj["content"])
            if isinstance(remote_data, dict):
                with self._lock:
                    loaded = self._deserialize_locked(remote_data)
                    payload = self._serialize_locked()
                if loaded:
                    self._save_local_payload(payload)
                    logger.info(
                        "Restored today's API usage from GitHub Gist (%d requests, %d tokens)",
                        payload["today_requests"],
                        payload["today_tokens"],
                    )
        except Exception:
            logger.warning("Invalid JSON in GitHub Gist API usage backup", exc_info=True)

    async def flush_cloud(self) -> None:
        """Immediately persist current daily counters to local disk and GitHub Gist if dirty."""
        with self._lock:
            if not self._dirty:
                return
            self._dirty = False
            payload = self._serialize_locked()

        self._save_local_payload(payload)
        if not self.cloud_backup_enabled:
            return

        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "discord-gemini-bot",
        }
        url = GIST_API_URL.format(gist_id=self.gist_id)
        body = {
            "files": {
                API_USAGE_GIST_FILENAME: {
                    "content": json.dumps(payload, ensure_ascii=False, indent=2)
                }
            }
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.patch(
                    url,
                    headers=headers,
                    json=body,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status >= 400:
                        self.last_cloud_error = f"HTTP {resp.status}"
                        logger.warning("GitHub Gist API usage save returned HTTP %s", resp.status)
                    else:
                        self.last_cloud_error = None
        except Exception as exc:
            self.last_cloud_error = type(exc).__name__
            logger.warning("Failed to push API usage backup to GitHub Gist", exc_info=True)

    def _schedule_persist(self) -> None:
        """Save locally immediately and schedule a debounced async cloud sync if a loop is running."""
        with self._lock:
            self._dirty = True
            payload = self._serialize_locked()
        self._save_local_payload(payload)

        if not self.cloud_backup_enabled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._flush_task is not None and not self._flush_task.done():
            return

        async def _debounced_flush() -> None:
            try:
                if self._cloud_debounce_seconds > 0:
                    await asyncio.sleep(self._cloud_debounce_seconds)
                await self.flush_cloud()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.warning("Debounced API usage cloud flush failed", exc_info=True)

        self._flush_task = loop.create_task(_debounced_flush())

    def _rollover_if_needed_locked(self, now_vn: datetime) -> None:
        day_key = now_vn.strftime("%Y-%m-%d")
        if day_key != self._day_key:
            self._day_key = day_key
            self._today_requests = 0
            self._today_success = 0
            self._today_tokens = 0
            self._today_429_count = 0
            self._window_started_at = now_vn.replace(hour=0, minute=0, second=0, microsecond=0)

    def _prune_minute_locked(self, now_mono: float) -> None:
        cutoff = now_mono - 60.0
        while self._minute_events and self._minute_events[0][0] < cutoff:
            self._minute_events.popleft()

    def is_primary_cooling_down(self, *, now_mono: float | None = None) -> bool:
        """Return True if the primary model is currently resting on cooldown."""
        mono = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            return mono < self._primary_cooldown_until

    def record_success(
        self,
        model: str,
        *,
        latency_ms: float,
        tokens: int = 0,
        now_vn: datetime | None = None,
        now_mono: float | None = None,
    ) -> None:
        """Record a successful Gemini API call."""
        dt = datetime.now(VN_TZ) if now_vn is None else now_vn.astimezone(VN_TZ)
        mono = time.monotonic() if now_mono is None else now_mono
        safe_tokens = max(0, int(tokens))
        safe_latency = max(0.0, float(latency_ms))

        with self._lock:
            self._rollover_if_needed_locked(dt)
            self._prune_minute_locked(mono)
            self._minute_events.append((mono, safe_tokens))
            self._recent_latencies_ms.append(safe_latency)
            self._today_requests += 1
            self._today_success += 1
            self._today_tokens += safe_tokens
            self._active_model = model
            if model == self._primary_model:
                self._primary_cooldown_until = 0.0
        self._schedule_persist()

    def record_error(
        self,
        model: str,
        *,
        is_rate_limit: bool = False,
        fallback_model: str | None = None,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        now_vn: datetime | None = None,
        now_mono: float | None = None,
    ) -> None:
        """Record a failed Gemini API attempt, updating 429 counters and primary cooldown."""
        dt = datetime.now(VN_TZ) if now_vn is None else now_vn.astimezone(VN_TZ)
        mono = time.monotonic() if now_mono is None else now_mono

        with self._lock:
            self._rollover_if_needed_locked(dt)
            self._prune_minute_locked(mono)
            self._minute_events.append((mono, 0))
            self._today_requests += 1
            if is_rate_limit:
                self._today_429_count += 1
                self._recent_429_at = mono
            if model == self._primary_model and fallback_model and fallback_model != self._primary_model:
                self._primary_cooldown_until = mono + max(1.0, cooldown_seconds)
                self._active_model = fallback_model
        self._schedule_persist()

    def snapshot(
        self,
        *,
        now_vn: datetime | None = None,
        now_mono: float | None = None,
    ) -> ApiUsageSnapshot:
        """Return a thread-safe point-in-time snapshot of all metrics."""
        dt = datetime.now(VN_TZ) if now_vn is None else now_vn.astimezone(VN_TZ)
        mono = time.monotonic() if now_mono is None else now_mono

        with self._lock:
            self._rollover_if_needed_locked(dt)
            self._prune_minute_locked(mono)

            on_fallback = mono < self._primary_cooldown_until and self._active_model != self._primary_model
            active_model = self._active_model if on_fallback else self._primary_model
            rpm = len(self._minute_events)
            tpm = sum(tok for _, tok in self._minute_events)
            avg_latency = (
                sum(self._recent_latencies_ms) / len(self._recent_latencies_ms)
                if self._recent_latencies_ms
                else None
            )
            recent_429_active = (
                self._recent_429_at is not None
                and (mono - self._recent_429_at) <= RECENT_429_WINDOW_SECONDS
            )

            return ApiUsageSnapshot(
                primary_model=self._primary_model,
                active_model=active_model,
                on_fallback=on_fallback,
                rpm=rpm,
                tpm=tpm,
                today_requests=self._today_requests,
                today_success=self._today_success,
                today_tokens=self._today_tokens,
                today_429_count=self._today_429_count,
                recent_429_active=recent_429_active,
                avg_latency_ms=avg_latency,
                day_key=self._day_key,
                window_started_at=self._window_started_at,
            )


async def ping_active_model(api_key: str | None, model: str) -> ApiPingResult:
    """Lightweight metadata GET ping against Gemini API (uses zero generation tokens)."""
    if not api_key:
        return ApiPingResult(ok=False, status_code=None, latency_ms=None, error_kind="not_configured")

    url = MODEL_PING_URL.format(model=model)
    headers = {"x-goog-api-key": api_key}
    started = time.perf_counter()
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                latency_ms = (time.perf_counter() - started) * 1000.0
                if resp.status == 200:
                    return ApiPingResult(ok=True, status_code=200, latency_ms=latency_ms)
                if resp.status == 429:
                    return ApiPingResult(
                        ok=False,
                        status_code=429,
                        latency_ms=latency_ms,
                        is_rate_limited=True,
                        error_kind="rate_limit",
                    )
                return ApiPingResult(
                    ok=False,
                    status_code=resp.status,
                    latency_ms=latency_ms,
                    error_kind="http_error",
                )
    except Exception:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return ApiPingResult(
            ok=False,
            status_code=None,
            latency_ms=latency_ms,
            error_kind="connection_error",
        )


def _format_duration_vi(total_seconds: int) -> str:
    """Format a duration in seconds into friendly Vietnamese (hours/minutes)."""
    safe_sec = max(0, int(total_seconds))
    hours, rem = divmod(safe_sec, 3600)
    minutes = rem // 60
    if hours > 0 and minutes > 0:
        return f"{hours} giờ {minutes} phút"
    if hours > 0:
        return f"{hours} giờ"
    if minutes > 0:
        return f"{minutes} phút"
    return "dưới 1 phút"


def _progress_bar(ratio: float, length: int = 10) -> str:
    """Render a 10-cell Unicode progress bar."""
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * length))
    return "█" * filled + "░" * (length - filled)


def build_api_status_embed(
    snapshot: ApiUsageSnapshot,
    ping: ApiPingResult,
    *,
    rpd_limit: int = 500,
    rpm_limit: int = 15,
    tpm_limit: int = 250_000,
    display_primary_model: str | None = None,
    display_fallback_model: str | None = None,
    now_vn: datetime | None = None,
) -> discord.Embed:
    """Build a minimal, non-technical 3-field Discord Embed showing live Gemini API status."""
    now = datetime.now(VN_TZ) if now_vn is None else now_vn.astimezone(VN_TZ)
    safe_rpd = max(1, int(rpd_limit))
    safe_rpm = max(1, int(rpm_limit))
    safe_tpm = max(1, int(tpm_limit))

    rpd_ratio = snapshot.today_requests / safe_rpd
    rpm_ratio = snapshot.rpm / safe_rpm
    tpm_ratio = snapshot.tpm / safe_tpm

    daily_exhausted = snapshot.today_requests >= safe_rpd
    minute_limited = (
        ping.is_rate_limited
        or snapshot.recent_429_active
        or snapshot.rpm >= safe_rpm
        or snapshot.tpm >= safe_tpm
    )
    connection_failed = not ping.ok and not ping.is_rate_limited

    # Determine status color (Red > Orange > Yellow > Green)
    if daily_exhausted or minute_limited or connection_failed:
        color = discord.Color.red()
        state = "red"
    elif rpd_ratio >= 0.80:
        color = discord.Color.orange()
        state = "orange"
    elif snapshot.on_fallback or rpm_ratio >= 0.70 or tpm_ratio >= 0.70 or snapshot.today_429_count > 0:
        color = discord.Color.gold()
        state = "yellow"
    else:
        color = discord.Color.green()
        state = "green"

    embed = discord.Embed(
        title="TÌNH TRẠNG HOẠT ĐỘNG AI",
        color=color,
        timestamp=now.astimezone(timezone.utc),
    )

    # 1) Model
    if snapshot.on_fallback:
        shown_model = display_fallback_model or snapshot.active_model
        model_line = f"`{shown_model}` *(đang chạy tạm model dự phòng do model chính bận)*"
    else:
        shown_model = display_primary_model or snapshot.active_model
        model_line = f"`{shown_model}`"

    if state == "red":
        if ping.error_kind == "not_configured":
            status_desc = "Chưa kết nối được dịch vụ AI."
        elif daily_exhausted:
            status_desc = "Đã hết lượt dùng trong ngày hôm nay."
        elif minute_limited:
            status_desc = "Đang chạm giới hạn lượt dùng, cần chờ hồi lại."
        else:
            status_desc = "Đang gặp lỗi kết nối tới máy chủ AI."
    elif state == "orange":
        speed_note = (
            f" · Tốc độ trung bình **~{snapshot.avg_latency_ms / 1000:.1f} giây/câu**"
            if snapshot.avg_latency_ms is not None
            else ""
        )
        status_desc = f"Hoạt động ổn định nhưng đã dùng gần chạm hạn mức ngày{speed_note}."
    elif state == "yellow":
        if snapshot.on_fallback:
            status_desc = "Model chính đang tạm nghỉ, bot đang chạy qua model dự phòng để duy trì phản hồi."
        else:
            status_desc = "Đang hơi bận do có nhiều yêu cầu cùng lúc."
    else:
        if snapshot.avg_latency_ms is not None:
            status_desc = f"Hoạt động ổn định · Tốc độ trung bình **~{snapshot.avg_latency_ms / 1000:.1f} giây/câu**."
        else:
            status_desc = "Hoạt động ổn định, sẵn sàng phản hồi."

    embed.add_field(
        name="MODEL",
        value=f"{model_line}\n{status_desc}",
        inline=False,
    )

    # 2) Hạn mức đã sử dụng hôm nay
    bar = _progress_bar(rpd_ratio, length=10)
    pct = min(100, int(round(rpd_ratio * 100)))
    denom = snapshot.today_success if snapshot.today_success > 0 else snapshot.today_requests
    avg_tokens = int(round(snapshot.today_tokens / denom)) if denom > 0 else 0

    usage_value = (
        f"`{bar}` **{pct}%** (`{snapshot.today_requests:,} / {safe_rpd:,}` lượt)\n"
        f"Tổng token hôm nay: **{snapshot.today_tokens:,}** *(trung bình ~{avg_tokens:,} token/lượt)*\n"
        f"Phút vừa qua: **{snapshot.rpm:,} / {safe_rpm:,}** lượt · **{snapshot.tpm:,} / {safe_tpm:,}** token"
    )
    embed.add_field(
        name="HẠN MỨC ĐÃ SỬ DỤNG HÔM NAY",
        value=usage_value,
        inline=False,
    )

    # 3) Dự báo thời gian còn lại
    next_midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    seconds_to_reset = max(1, int((next_midnight - now).total_seconds()))
    reset_text = _format_duration_vi(seconds_to_reset)
    remaining_rpd = max(0, safe_rpd - snapshot.today_requests)

    if daily_exhausted:
        forecast_value = (
            f"Đã hết lượt trong ngày hôm nay. Vui lòng đợi tới **00:00 (GMT+7)** "
            f"*(còn {reset_text})* để làm mới ngày mới."
        )
    elif minute_limited:
        forecast_value = (
            f"Đang chạm giới hạn phút — hãy chờ **~1 phút** để hồi lại, "
            f"hoặc đợi tới **00:00 (GMT+7)** *(còn {reset_text})* để làm mới ngày mới."
        )
    elif snapshot.today_requests == 0:
        forecast_value = (
            f"Dư sức dùng tới hết ngày mà không lo cạn "
            f"*(còn **{remaining_rpd:,} lượt**, còn **{reset_text}** tới 00:00 GMT+7)*."
        )
    else:
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        window_start = max(today_start, snapshot.window_started_at.astimezone(VN_TZ))
        elapsed_seconds = max((now - window_start).total_seconds(), 900.0)
        rate_per_second = snapshot.today_requests / elapsed_seconds
        seconds_to_empty = int(remaining_rpd / rate_per_second) if rate_per_second > 0 else seconds_to_reset + 1

        if seconds_to_empty >= seconds_to_reset:
            forecast_value = (
                f"Dư sức dùng tới hết ngày mà không lo cạn "
                f"*(còn **{remaining_rpd:,} lượt**, còn **{reset_text}** tới 00:00 GMT+7)*."
            )
        else:
            empty_text = _format_duration_vi(seconds_to_empty)
            forecast_value = (
                f"Với tốc độ hiện tại, ước tính còn khoảng **{empty_text}** nữa sẽ cạn "
                f"*(còn **{remaining_rpd:,} lượt**, mốc làm mới 00:00 GMT+7 sau {reset_text})*."
            )

    embed.add_field(
        name="DỰ BÁO THỜI GIAN CÒN LẠI",
        value=forecast_value,
        inline=False,
    )

    return embed
