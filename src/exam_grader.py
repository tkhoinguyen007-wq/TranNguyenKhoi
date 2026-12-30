"""Channel transcript scanner and AI-assisted SA-MP exam grader for `/chamdiem`."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta, timezone
from typing import TYPE_CHECKING, Any, Sequence

import discord

from src.exam_manager import (
    _split_embed_text,
    extract_json_object,
    extract_room_owner_id,
)
from src.samp_rules import SAMP_RULES, GtaAeCommand
from src.ticket_manager import extract_ticket_owner_id

if TYPE_CHECKING:
    from src.bot import DiscordGeminiBot


logger = logging.getLogger(__name__)
VN_TZ = timezone(timedelta(hours=7))

MAX_TRANSCRIPT_CHARS = 28_000
MAX_SCAN_MESSAGES_DEFAULT = 200
CHAMDIEM_RESULT_MARKER = "KẾT QUẢ CHẤM BÀI THI"


@dataclass(frozen=True)
class GradedItem:
    """Single graded question inside an exam section."""

    label: str
    question: str
    score: float
    max_score: float
    status: str  # "full" | "partial" | "zero"
    note: str = ""
    matched: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class GradedPart:
    """One graded exam section (Rules, Scenarios, STAFF Ops, etc.)."""

    part_title: str
    part_type: str  # "rules" | "scenarios" | "staff" | "other"
    items: tuple[GradedItem, ...]
    score: float
    max_score: float
    note: str = ""


@dataclass(frozen=True)
class ChannelGradingResult:
    """Deterministic scored result computed in Python from Gemini's JSON rubric."""

    detected_mode: str
    candidate_name: str
    examiner_name: str
    parts: tuple[GradedPart, ...]
    total_score: float
    total_max: float
    overall_comment: str
    scanned_messages: int = 0


CHANNEL_GRADE_SYSTEM_INSTRUCTION = (
    "Bạn là giám khảo chấm bài thi SA-MP & Nghiệp vụ STAFF chuyên nghiệp, công bằng và chính xác của server GTA-AE.\n"
    "Nhiệm vụ: Đọc toàn bộ đoạn hội thoại (transcript) của một phòng thi trong server Discord, "
    "tự phân tách đâu là ĐỀ BÀI / CÂU HỎI của giám khảo (hoặc bot đề thi) và đâu là BÀI LÀM / CÂU TRẢ LỜI của thí sinh, "
    "sau đó chấm điểm chi tiết TỪNG PHẦN và TỪNG CÂU HỎI theo đúng thang điểm chuẩn GTA-AE.\n"
    "CHỈ trả về ĐÚNG 1 đối tượng JSON hợp lệ, KHÔNG kèm văn bản ngoài JSON.\n\n"
    "QUY TẮC CHẤM CHUẨN GTA-AE (giống /thithu):\n"
    "1. PHẦN LUẬT SA-MP (part_type = 'rules'):\n"
    "   - Mỗi câu luật chuẩn = 0.25 điểm (trừ khi giám khảo ghi rõ thang điểm khác trong đề).\n"
    "   - Đúng CẢ tên tiếng Anh VÀ định nghĩa: 0.25đ (status='full').\n"
    "   - Thiếu hoặc sai 1 trong 2 ý (chỉ đúng tiếng Anh hoặc chỉ đúng định nghĩa): 0.15đ (status='partial').\n"
    "   - Sai cả 2 ý hoặc bỏ trống / không trả lời: 0.0đ (status='zero').\n"
    "   - Với bài Support: nếu thí sinh KHÔNG nêu tên tiếng Anh ở bất kỳ câu luật nào, tổng Phần 1 tối đa 0.75đ.\n"
    "2. PHẦN TÌNH HUỐNG LUẬT SA-MP (part_type = 'scenarios'):\n"
    "   - Xác định đúng danh sách lỗi vi phạm luật SA-MP có trong từng tình huống của đề bài (đối chiếu sổ tay 39 luật GTA-AE).\n"
    "   - Thang điểm mỗi lỗi vi phạm: Support = 0.5đ/lỗi (thường 2 TH, 6 lỗi = 3đ); Advisors = 0.35đ/lỗi (2 TH, 10 lỗi = 3.5đ); "
    "M.D = 0.5đ/lỗi (2 TH, 10 lỗi = 5đ); hoặc dùng đúng thang điểm mà giám khảo ghi trong đề.\n"
    "   - Liệt kê rõ `matched` (các mã luật thí sinh tìm đúng) và `missing` (các mã luật thí sinh bỏ sót/chưa chỉ ra).\n"
    "3. PHẦN NGHIỆP VỤ STAFF (part_type = 'staff'):\n"
    "   - Câu hỏi lệnh game: đối chiếu chính xác danh sách lệnh thật GTA-AE được cung cấp.\n"
    "   - Tình huống xử lý STAFF (các ý a, b, c, d...): chấm riêng từng ý theo đúng trọng số (Support: 2 câu lệnh 0.5đ/câu + TH 4 ý a=1đ, b=1đ, c=1đ, d=2đ; "
    "Advisors: 2 câu lệnh 1đ/câu + TH1 1đ + TH2 a=0.5đ, b=0.5đ, c=1đ; M.D dự phòng: 1 câu lệnh 1đ + TH 4 ý 1đ/ý; hoặc đúng trọng số giám khảo ghi trong đề).\n"
    "   - Kiểm tra kỹ xem thí sinh có xử lý đúng bẫy (nếu đề có gài bẫy) hay trả lời sơ sài không.\n"
    "   - TUYỆT ĐỐI KHÔNG yêu cầu thí sinh trích Nội quy Staff S01..S33 hay xử phạt CP/checkpoint/BKD.\n"
    "4. Nếu đoạn chat chỉ thi 1 hoặc 2 phần (không đủ cả 3 phần), CHỈ chấm những phần và câu hỏi thực sự xuất hiện trong đoạn chat — KHÔNG tự bịa thêm câu hỏi.\n"
    "5. Nếu giám khảo có chấm dở hoặc trao đổi nhắc nhở, chỉ dựa trên ĐỀ BÀI và BÀI LÀM của thí sinh để đánh giá khách quan.\n"
    "6. Giữ mỗi `note` súc tích, rõ lý do cộng/trừ điểm (1 câu tiếng Việt ≤ 140 ký tự)."
)


def _is_ignorable_bot_message(message: Any) -> bool:
    """Skip ticket welcome banners and previous `/chamdiem` scorecards so re-grading stays clean."""
    if not getattr(message.author, "bot", False):
        return False
    embeds = getattr(message, "embeds", None) or ()
    for emb in embeds:
        title = (getattr(emb, "title", None) or "").upper()
        if CHAMDIEM_RESULT_MARKER in title:
            return True
        if title in ("MIC PHỎNG VẤN", "PHÒNG THI", "PHÒNG KHIẾU NẠI RIÊNG", "XÁC NHẬN HUỶ PHÒNG"):
            return True
    content = (getattr(message, "content", None) or "").strip()
    if not content and not embeds:
        return True
    return False


def _format_single_message_for_transcript(
    message: Any,
    *,
    candidate_id: int | None,
    is_manager_fn: Any,
) -> str | None:
    """Format one Discord message (text + relevant embeds + attachment names) for grading."""
    if _is_ignorable_bot_message(message):
        return None

    parts: list[str] = []
    content = (getattr(message, "content", None) or "").strip()
    if content:
        parts.append(content)

    for emb in getattr(message, "embeds", None) or ():
        emb_lines: list[str] = []
        title = (getattr(emb, "title", None) or "").strip()
        desc = (getattr(emb, "description", None) or "").strip()
        if title:
            emb_lines.append(f"[{title}]")
        if desc:
            emb_lines.append(desc)
        for fld in getattr(emb, "fields", None) or ():
            fname = (getattr(fld, "name", None) or "").strip()
            fval = (getattr(fld, "value", None) or "").strip()
            if fname or fval:
                emb_lines.append(f"{fname}: {fval}")
        if emb_lines:
            parts.append("\n".join(emb_lines))

    attachments = getattr(message, "attachments", None) or ()
    if attachments:
        att_names = ", ".join(getattr(a, "filename", "file") for a in attachments)
        parts.append(f"[Đính kèm: {att_names}]")

    body = "\n".join(parts).strip()
    if not body:
        return None

    author = message.author
    author_name = (
        getattr(author, "display_name", None)
        or getattr(author, "name", None)
        or str(getattr(author, "id", "unknown"))
    )
    if getattr(author, "bot", False):
        role_tag = "BOT"
    elif candidate_id is not None and getattr(author, "id", None) == candidate_id:
        role_tag = "THÍ SINH"
    elif callable(is_manager_fn) and is_manager_fn(author):
        role_tag = "QUẢN LÍ / GIÁM KHẢO"
    else:
        role_tag = "THÀNH VIÊN"

    created_at = getattr(message, "created_at", None)
    ts_str = (
        created_at.astimezone(VN_TZ).strftime("%H:%M:%S")
        if created_at is not None
        else "--:--:--"
    )
    return f"[{ts_str}] [{role_tag}] {author_name}: {body}"


def build_channel_transcript(
    messages: Sequence[Any],
    *,
    candidate_id: int | None = None,
    is_manager_fn: Any = None,
    max_chars: int = MAX_TRANSCRIPT_CHARS,
) -> tuple[str, int]:
    """Convert channel messages (oldest-first) into a clean, bounded grading transcript.

    Returns ``(transcript_text, included_message_count)``.
    """
    formatted_lines: list[str] = []
    for msg in messages:
        line = _format_single_message_for_transcript(
            msg,
            candidate_id=candidate_id,
            is_manager_fn=is_manager_fn,
        )
        if line:
            formatted_lines.append(line)

    if not formatted_lines:
        return ("", 0)

    # Keep the most recent messages if transcript exceeds max_chars
    kept: list[str] = []
    total_chars = 0
    for line in reversed(formatted_lines):
        add_len = len(line) + 1
        if total_chars + add_len > max_chars and kept:
            break
        kept.append(line)
        total_chars += add_len
    kept.reverse()
    return ("\n".join(kept), len(kept))


def _build_samp_rules_reference() -> str:
    """Compact official 39-rule GTA-AE SA-MP reference block."""
    lines = ["=== SỔ TAY 39 LUẬT SA-MP CHÍNH THỨC GTA-AE ==="]
    for r in SAMP_RULES:
        lines.append(f"- {r.code} ({r.english}): {r.definition}")
    return "\n".join(lines)


def _build_commands_reference(commands: Sequence[GtaAeCommand]) -> str:
    """Compact GTA-AE command reference block (built-in + /themlenh)."""
    if not commands:
        return ""
    lines = ["=== DANH SÁCH LỆNH GAME GTA-AE CHÍNH THỨC ==="]
    for cmd in commands:
        lines.append(f"- {cmd.command}: {cmd.meaning}")
    return "\n".join(lines)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:  # NaN
        return default
    return num


def compute_channel_grading_result(
    raw_json: dict[str, Any],
    *,
    requested_mode: str = "auto",
    fallback_candidate: str = "Thí sinh",
    scanned_messages: int = 0,
) -> ChannelGradingResult:
    """Deterministically validate, clamp, and sum all item/part/total scores in Python."""
    detected_mode = str(raw_json.get("detected_mode") or "").strip()
    if not detected_mode:
        mode_labels = {
            "support": "Support STAFF",
            "advisors": "Advisors",
            "md": "Manager Department (M.D)",
        }
        detected_mode = mode_labels.get(requested_mode, "Tự động nhận diện")

    candidate_name = str(raw_json.get("candidate_name") or "").strip() or fallback_candidate
    examiner_name = str(raw_json.get("examiner_name") or "").strip()

    raw_parts = raw_json.get("parts") or []
    graded_parts: list[GradedPart] = []
    grand_score = 0.0
    grand_max = 0.0

    for idx, p_rec in enumerate(raw_parts, start=1):
        if not isinstance(p_rec, dict):
            continue
        part_title = str(p_rec.get("part_title") or f"PHẦN {idx}").strip()
        part_type = str(p_rec.get("part_type") or "other").strip().lower()
        part_note = str(p_rec.get("part_note") or p_rec.get("note") or "").strip()

        raw_items = p_rec.get("items") or []
        items: list[GradedItem] = []
        part_score = 0.0
        part_max = 0.0

        for q_idx, i_rec in enumerate(raw_items, start=1):
            if not isinstance(i_rec, dict):
                continue
            label = str(i_rec.get("label") or f"Câu {q_idx}").strip()
            question = str(i_rec.get("question") or "").strip()
            max_pts = max(0.0, round(_safe_float(i_rec.get("max_score"), 0.0), 2))
            raw_pts = _safe_float(i_rec.get("score"), 0.0)
            pts = round(min(max_pts, max(0.0, raw_pts)) if max_pts > 0 else max(0.0, raw_pts), 2)

            raw_status = str(i_rec.get("status") or "").strip().lower()
            if raw_status not in ("full", "partial", "zero"):
                if max_pts > 0 and pts >= max_pts - 1e-6:
                    raw_status = "full"
                elif pts > 0:
                    raw_status = "partial"
                else:
                    raw_status = "zero"

            matched = tuple(
                str(c).strip().upper()
                for c in (i_rec.get("matched") or i_rec.get("matched_codes") or [])
                if str(c).strip()
            )
            missing = tuple(
                str(c).strip().upper()
                for c in (i_rec.get("missing") or i_rec.get("missing_codes") or [])
                if str(c).strip()
            )
            note = str(i_rec.get("note") or "").strip()

            items.append(
                GradedItem(
                    label=label,
                    question=question,
                    score=pts,
                    max_score=max_pts,
                    status=raw_status,
                    note=note,
                    matched=matched,
                    missing=missing,
                )
            )
            part_score += pts
            part_max += max_pts

        part_score = round(part_score, 2)
        part_max = round(part_max, 2)

        # Enforce Support Part 1 cap (max 0.75) if AI flagged no_english_in_rules=True
        is_support_mode = "support" in detected_mode.lower() or requested_mode == "support"
        if (
            is_support_mode
            and part_type == "rules"
            and bool(p_rec.get("no_english_provided"))
            and part_score > 0.75
        ):
            part_score = 0.75
            cap_note = "Giới hạn tối đa 0.75đ do không có ký hiệu tiếng Anh."
            part_note = f"{part_note} {cap_note}".strip() if part_note else cap_note

        graded_parts.append(
            GradedPart(
                part_title=part_title,
                part_type=part_type,
                items=tuple(items),
                score=part_score,
                max_score=part_max,
                note=part_note,
            )
        )
        grand_score += part_score
        grand_max += part_max

    overall_comment = str(raw_json.get("overall_comment") or "").strip()
    return ChannelGradingResult(
        detected_mode=detected_mode,
        candidate_name=candidate_name,
        examiner_name=examiner_name,
        parts=tuple(graded_parts),
        total_score=round(grand_score, 2),
        total_max=round(grand_max, 2),
        overall_comment=overall_comment,
        scanned_messages=scanned_messages,
    )


def format_channel_grading_embeds(result: ChannelGradingResult) -> list[discord.Embed]:
    """Render a ChannelGradingResult into consistent, clean Discord Embeds (matching /thithu)."""
    ratio = (result.total_score / result.total_max) if result.total_max > 0 else 0.0
    if ratio >= 0.8:
        color = discord.Color.green()
    elif ratio >= 0.5:
        color = discord.Color.gold()
    else:
        color = discord.Color.red()

    pct_str = f"{round(ratio * 100)}%" if result.total_max > 0 else "—"
    header_lines = [
        f"**Thí sinh:** `{result.candidate_name}`",
        f"**Chế độ / Đề thi:** {result.detected_mode}",
    ]
    if result.examiner_name:
        header_lines.append(f"**Giám khảo:** `{result.examiner_name}`")
    header_lines.append(
        f"**TỔNG ĐIỂM:** **`{result.total_score:.2f} / {result.total_max:.2f} điểm`** ({pct_str})"
    )

    body_lines = list(header_lines)
    if not result.parts:
        body_lines.append(
            "\nKhông nhận diện được câu hỏi / bài làm cụ thể nào trong đoạn chat để chấm điểm."
        )
    else:
        for part in result.parts:
            body_lines.append(
                f"\n**{part.part_title.upper()} ({part.score:.2f} / {part.max_score:.2f}đ)**"
            )
            if part.note:
                body_lines.append(f"*{part.note}*")
            for item in part.items:
                icon = (
                    "✅"
                    if item.status == "full"
                    else ("⚠️" if item.status == "partial" else "❌")
                )
                extra_bits: list[str] = []
                if item.matched:
                    extra_bits.append(f"Đúng: {', '.join(item.matched)}")
                if item.missing:
                    extra_bits.append(f"Thiếu: {', '.join(item.missing)}")
                if item.note:
                    extra_bits.append(item.note)
                detail_str = f" — {' | '.join(extra_bits)}" if extra_bits else ""
                body_lines.append(
                    f"{icon} **{item.label}** (`{item.score:.2f}/{item.max_score:.2f}đ`){detail_str}"
                )

    if result.overall_comment:
        body_lines.append(f"\n**NHẬN XÉT TỔNG QUÁT**\n{result.overall_comment}")

    full_body = "\n".join(body_lines)
    chunks = _split_embed_text(full_body, max_length=3800) or ["(Không có nội dung chấm điểm)"]
    embeds: list[discord.Embed] = []
    for idx, chunk in enumerate(chunks):
        title = (
            f"{CHAMDIEM_RESULT_MARKER} — {result.candidate_name}"
            if idx == 0
            else f"{CHAMDIEM_RESULT_MARKER} (tiếp)"
        )
        embed = discord.Embed(title=title, description=chunk, color=color)
        if idx == len(chunks) - 1:
            embed.set_footer(
                text=f"Đã quét {result.scanned_messages} tin nhắn trong kênh • Chấm theo chuẩn GTA-AE"
            )
        embeds.append(embed)
    return embeds


async def grade_channel_conversation(
    bot: "DiscordGeminiBot",
    channel: Any,
    *,
    requested_mode: str = "auto",
    candidate: discord.Member | discord.User | None = None,
    message_limit: int = MAX_SCAN_MESSAGES_DEFAULT,
) -> ChannelGradingResult:
    """Scan ``channel`` messages, grade every exam part & question via Gemini JSON, and sum scores."""
    raw_messages: list[Any] = []
    async for msg in channel.history(limit=message_limit, oldest_first=True):
        raw_messages.append(msg)

    # Identify candidate ID: explicit parameter > room owner in topic/voice > None (AI infers)
    candidate_id: int | None = getattr(candidate, "id", None) if candidate is not None else None
    if candidate_id is None:
        candidate_id = (
            bot.ticket_manager.get_room_owner_id(channel)
            or extract_ticket_owner_id(channel)
            or extract_room_owner_id(channel)
        )

    fallback_candidate = "Thí sinh"
    if candidate is not None:
        fallback_candidate = (
            bot.event_store.get_user_character_name(candidate.id)
            or getattr(candidate, "display_name", None)
            or getattr(candidate, "name", None)
            or fallback_candidate
        )
    elif candidate_id is not None:
        stored = bot.event_store.get_user_character_name(candidate_id)
        if stored:
            fallback_candidate = stored

    transcript, included_count = build_channel_transcript(
        raw_messages,
        candidate_id=candidate_id,
        is_manager_fn=bot.is_api_manager,
    )
    if included_count < 2 or not transcript.strip():
        raise ValueError(
            "Kênh này chưa có đủ đoạn chat đề bài và câu trả lời (cần ít nhất 2 tin nhắn) để chấm điểm."
        )

    mode_hint_map = {
        "support": "Chế độ thi chỉ định: Bài thi Support STAFF (10đ: Phần 1 gồm 4 luật 1đ, tối đa 0.75đ nếu thiếu tiếng Anh; Phần 2 gồm 2 TH 6 lỗi × 0.5đ = 3đ; Phần 3 gồm 2 câu lệnh 1đ + 1 TH 4 ý a/b/c/d 5đ).",
        "advisors": "Chế độ thi chỉ định: Bài thi Advisors (10đ: Phần 1 gồm 6 luật 1.5đ; Phần 2 gồm 2 TH phức tạp 10 lỗi × 0.35đ = 3.5đ; Phần 3 gồm 2 câu lệnh 2đ + TH1 1đ + TH2 3 ý a/b/c 2đ).",
        "md": "Chế độ thi chỉ định: Bài thi Manager Department - M.D (10đ chính + 5đ dự phòng: Phần 1 gồm 20 luật 5đ; Phần 2 gồm 2 TH 10 lỗi × 0.5đ = 5đ; Phần 3 dự phòng nếu có gồm 1 câu lệnh 1đ + 1 TH 4 ý 4đ).",
        "auto": "Chế độ thi: Tự động nhận diện (Support / Advisors / M.D / đề luyện tập tự do) dựa theo cấu trúc câu hỏi trong đoạn chat.",
    }
    mode_hint = mode_hint_map.get(requested_mode, mode_hint_map["auto"])

    exam_kb = bot.knowledge_store.build_exam_prompt_section(max_chars=3000)
    all_cmds = bot.get_all_game_commands()

    prompt_sections = [
        mode_hint,
        f"Tên thí sinh gợi ý (nếu không thấy tên rõ hơn trong chat): {fallback_candidate}",
        "",
        "Hãy trả về ĐÚNG 1 đối tượng JSON theo schema:",
        "{",
        '  "detected_mode": "Support STAFF / Advisors / M.D / Tự do",',
        '  "candidate_name": "Tên thí sinh",',
        '  "examiner_name": "Tên giám khảo (hoặc chuỗi rỗng nếu không rõ)",',
        '  "parts": [',
        "    {",
        '      "part_title": "PHẦN 1: LUẬT SA-MP",',
        '      "part_type": "rules",',
        '      "no_english_provided": false,',
        '      "part_note": "ghi chú ngắn của phần nếu cần (hoặc rỗng)",',
        '      "items": [',
        "        {",
        '          "label": "CR",',
        '          "question": "Câu hỏi ngắn gọn",',
        '          "score": 0.25,',
        '          "max_score": 0.25,',
        '          "status": "full",',
        '          "matched": [],',
        '          "missing": [],',
        '          "note": "Đúng cả tên tiếng Anh (Car Ramming) và định nghĩa."',
        "        }",
        "      ]",
        "    }",
        "  ],",
        '  "overall_comment": "Nhận xét tổng quát 2-3 câu về điểm mạnh, lỗi cần khắc phục và đánh giá chung."',
        "}",
        "",
        _build_samp_rules_reference(),
        "",
        _build_commands_reference(all_cmds),
    ]
    if exam_kb:
        prompt_sections.extend(["", exam_kb])

    prompt_sections.extend(
        [
            "",
            "=== TOÀN BỘ ĐOẠN CHAT CỦA KÊNH CẦN CHẤM ĐIỂM (TỪ CŨ ĐẾN MỚI) ===",
            transcript,
        ]
    )

    raw_output = await bot.ai_service.generate_stateless(
        "\n".join(prompt_sections),
        system_instruction=CHANNEL_GRADE_SYSTEM_INSTRUCTION,
        include_knowledge=False,
        include_skills=True,
    )
    parsed = extract_json_object(raw_output)
    return compute_channel_grading_result(
        parsed,
        requested_mode=requested_mode,
        fallback_candidate=fallback_candidate,
        scanned_messages=included_count,
    )
