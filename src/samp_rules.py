"""Official GTA-AE SA-MP rules catalog, exam mode specifications, and deterministic scoring."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SampRule:
    """Single official SA-MP rule with short code, English name, and Vietnamese definition."""

    code: str
    english: str
    definition: str
    tier: str = "basic"  # "basic" | "advanced"


# Official GTA-AE SA-MP violation rules (sourced from server rulebook #37, #49, #50 + KOS)
SAMP_RULES: tuple[SampRule, ...] = (
    SampRule("MG", "Metagaming", "Dùng thông tin OOC (ngoài nhân vật, VD xem livestream/Discord) đưa vào IC trong game.", "basic"),
    SampRule("PG", "Powergaming", "Ép nhân vật làm việc phi thực tế/vượt khả năng hoặc ép người khác nhận kết quả khi chưa kịp phản ứng RP.", "basic"),
    SampRule("NB", "NonRP Behaviour", "Cư xử phi thực tế, dùng hoạt ảnh tác động lên người khác khi chưa có tương tác RP phù hợp.", "basic"),
    SampRule("AR", "Avoiding Roleplay", "Cố tình né tránh hoặc phá bỏ tình huống nhập vai (RP) đang diễn ra.", "basic"),
    SampRule("LTA", "Log/AFK to Avoid", "Thoát game hoặc AFK để trốn tránh tình huống RP (VD: sắp bị cảnh sát bắt hoặc đang bị cướp).", "basic"),
    SampRule("ATIP", "Alt in Public", "AFK giữa đường hoặc tại khu vực công cộng đông người.", "basic"),
    SampRule("NN", "NonRP Name", "Đặt tên nhân vật thiếu thực tế, không đúng định dạng tên người hoặc dùng chuỗi viết tắt vô nghĩa.", "basic"),
    SampRule("CA", "Clone Account", "Một người sử dụng từ 2 tài khoản trở lên hoặc tạo tài khoản phụ để gian lận, quấy rối.", "basic"),
    SampRule("MF", "Money Farm", "Dùng nhiều tài khoản chuyển tiền qua lại để tích lũy, cày tiền bất hợp pháp.", "basic"),
    SampRule("DM", "Deathmatching", "Tấn công hoặc giết người khác không có lý do/tình huống RP hợp lý (không báo trước qua /md).", "basic"),
    SampRule("KOS", "Kill On Sight", "Tấn công hoặc giết người ngay khi vừa nhìn thấy mà không có bất kỳ tương tác RP nào trước đó.", "basic"),
    SampRule("RK", "Revenge Killing", "Sau khi chết (mất trí nhớ 30 phút trước lúc chết) lại quay về trả thù người đã giết mình.", "basic"),
    SampRule("SK", "Spawn Killing", "Giết người vừa mới vào game, vừa bước ra khỏi cửa (door) hoặc vừa xuất viện.", "basic"),
    SampRule("RC", "Rush Cover", "Tự ý lao vào bắn hùa trong cuộc đấu súng không liên quan đến mình.", "basic"),
    SampRule("HGF", "Healing Gun Fight", "Rời khỏi khu vực giao tranh để hồi đầy máu rồi quay lại tiếp tục bắn nhau.", "basic"),
    SampRule("WBA", "War Bug Armor", "Lợi dụng nghề bán giáp để nạp thêm giáp liên tục giữa lúc đang giao tranh.", "basic"),
    SampRule("AE", "Animation Exploit", "Lạm dụng hoạt ảnh (/anim, lặp /fallover...) để né đạn hoặc hồi máu bất thường.", "basic"),
    SampRule("BH", "Bunny Hopping", "Nhảy liên tục khi chạy không có chướng ngại vật để di chuyển nhanh hơn hoặc né đạn.", "basic"),
    SampRule("CR", "Car Ramming", "Dùng phương tiện/xe tông, đâm người khác vô cớ đến chết hoặc gây thương vong.", "basic"),
    SampRule("CP", "Car Parking", "Đỗ xe đè lên người khác đến khi mất máu hoặc tử vong.", "basic"),
    SampRule("ND", "NonRP Driving", "Lái xe phi thực tế, phóng xe vào đám đông gây hoảng loạn hoặc chạy địa hình vô lý.", "basic"),
    SampRule("CS", "Car Surfing", "Đứng trên nóc hoặc thân xe đang di chuyển một cách phi thực tế.", "basic"),
    SampRule("NJ", "Ninja Jacking", "Tự ý cướp/đẩy người khác ra khỏi xe mà không có lý do hay tương tác RP.", "basic"),
    SampRule("NF", "NonRP Flying", "Điều khiển máy bay/trực thăng phi thực tế như bay sát mặt đường hoặc đỗ giữa đường phố.", "basic"),
    SampRule("BK", "Blade Killing", "Dùng cánh quạt trực thăng chém giết người khác.", "basic"),
    SampRule("CB", "Cop Baiting", "Cố tình khiêu khích, chọc phá cảnh sát để họ đuổi theo mua vui.", "basic"),
    SampRule("RT", "Rush Tazer", "Lạm dụng súng điện (tazer) khi đang đấu súng hoặc thi hành công vụ sai quy định.", "basic"),
    SampRule("NS", "NonRP Selling/Buying", "Mua bán hàng cấm (vũ khí, chất cấm...) công khai ngay tại nơi công cộng (NS: bán, NB: mua).", "basic"),
    SampRule("RM", "Running Man", "Lạm dụng /animlist để chạy nhanh bất thường.", "advanced"),
    SampRule("QS", "Crack Shoot / Quick Spawn", "Vừa di chuyển vừa đổi súng liên tục để bỏ qua thời gian nạp đạn.", "advanced"),
    SampRule("DB", "Drive-by", "Ngồi ghế khách xả súng từ trên xe để né sát thương khi thiếu RP hợp lý.", "advanced"),
    SampRule("AFW", "Abuse Faction Weapon", "Thành viên tổ chức dùng vũ khí sát thương bắn chết người bỏ chạy thay vì dùng súng điện bắt giữ.", "advanced"),
    SampRule("RP2", "Random Punching", "Đấm đánh liên tục vào người khác không có lý do RP.", "advanced"),
    SampRule("DB2", "Doctor Baiting", "Chọc phá, khiêu khích hoặc cản trở nhân viên cứu thương đang làm nhiệm vụ.", "advanced"),
    SampRule("NT", "NonRP Toys", "Gắn hoặc sử dụng đồ trang trí (toys) phi thực tế nơi công cộng (VD: hiệu ứng lửa, phóng to quá khổ).", "advanced"),
    SampRule("NC", "NonRP Crash", "Sau khi va chạm mạnh với xe/tường/cột không dừng tại chỗ ít nhất 30 giây để nhập vai tai nạn.", "advanced"),
    SampRule("ACC", "Abuse Chat Channels", "Sử dụng sai mục đích các kênh chat (VD: gọi xe, gọi cứu thương hoặc quảng cáo trên /newb, /ooc).", "advanced"),
    SampRule("CR2", "Chicken Running", "Chạy theo kiểu ziczac hoặc chạy vòng vòng một cách NonRP để né đạn.", "advanced"),
    SampRule("CK", "Character Kill", "Khai tử nhân vật vĩnh viễn (chỉ hợp lệ khi có sự đồng ý của người chơi và báo Admin).", "advanced"),
)

RULES_BY_CODE: dict[str, SampRule] = {rule.code.upper(): rule for rule in SAMP_RULES}

MAX_PRACTICE_RULES = 37
MAX_PRACTICE_SCENARIOS = 3
MAX_PRACTICE_ERRORS_PER_SCENARIO = 10
SECONDS_PER_RULE = 60
SECONDS_PER_SCENARIO_ERROR = 50

RULE_FULL_POINTS = 0.25
RULE_PARTIAL_POINTS = 0.15


@dataclass(frozen=True)
class StaffSubQuestionSpec:
    """Single sub-question inside a STAFF operational scenario."""

    label: str
    points: float
    difficulty: str


@dataclass(frozen=True)
class StaffCaseSpec:
    """One STAFF operational scenario with weighted sub-questions."""

    title: str
    sub_questions: tuple[StaffSubQuestionSpec, ...]

    @property
    def max_points(self) -> float:
        return round(sum(q.points for q in self.sub_questions), 2)


@dataclass(frozen=True)
class ExamModeConfig:
    """Complete structure, timing, role gating, and scoring config for an exam mode."""

    mode_key: str
    display_name: str
    required_roles: tuple[str, ...]  # empty = open to all
    num_rules: int
    rule_seconds: int
    support_no_english_cap: float | None  # Support Part 1 cap 0.75 if no English codes/names given
    scenario_error_counts: tuple[int, ...]  # e.g. (2, 4) for 2 scenarios totaling 6 errors
    points_per_scenario_error: float
    scenario_seconds: int
    scenario_complexity: str  # "standard" | "complex" | "tiered"
    staff_command_count: int
    points_per_staff_command: float
    staff_cases: tuple[StaffCaseSpec, ...]
    staff_seconds: int
    staff_is_optional_reserve: bool = False  # True for M.D Part 3

    @property
    def max_rule_points(self) -> float:
        return round(self.num_rules * RULE_FULL_POINTS, 2)

    @property
    def max_scenario_points(self) -> float:
        return round(sum(self.scenario_error_counts) * self.points_per_scenario_error, 2)

    @property
    def max_staff_points(self) -> float:
        cmd_pts = self.staff_command_count * self.points_per_staff_command
        case_pts = sum(c.max_points for c in self.staff_cases)
        return round(cmd_pts + case_pts, 2)

    def max_total_points(self, *, include_staff: bool = True) -> float:
        total = self.max_rule_points + self.max_scenario_points
        if include_staff:
            total += self.max_staff_points
        return round(total, 2)


def build_support_exam_config() -> ExamModeConfig:
    """Bài thi Support STAFF (10 điểm): 4 luật (1đ) + 2 TH/6 lỗi (3đ) + Nghiệp vụ (6đ)."""
    return ExamModeConfig(
        mode_key="support",
        display_name="Thi thử Support",
        required_roles=("helper",),
        num_rules=4,
        rule_seconds=4 * SECONDS_PER_RULE,  # 240s
        support_no_english_cap=0.75,
        scenario_error_counts=(2, 4),
        points_per_scenario_error=0.5,
        scenario_seconds=6 * SECONDS_PER_SCENARIO_ERROR,  # 300s (100s + 200s)
        scenario_complexity="standard",
        staff_command_count=2,
        points_per_staff_command=0.5,
        staff_cases=(
            StaffCaseSpec(
                title="Tình huống nghiệp vụ STAFF chuyên sâu",
                sub_questions=(
                    StaffSubQuestionSpec("a", 1.0, "Phản ứng / Dễ"),
                    StaffSubQuestionSpec("b", 1.0, "Phân tích / Trung bình"),
                    StaffSubQuestionSpec("c", 1.0, "Xử lý / Khó"),
                    StaffSubQuestionSpec("d", 2.0, "Biến cố / Gài bẫy nâng cao"),
                ),
            ),
        ),
        staff_seconds=480,
        staff_is_optional_reserve=False,
    )


def build_advisors_exam_config() -> ExamModeConfig:
    """Bài thi Advisors (10 điểm): 6 luật (1.5đ) + 2 TH/10 lỗi (3.5đ) + Nghiệp vụ (5đ)."""
    return ExamModeConfig(
        mode_key="advisors",
        display_name="Thi thử Advisors",
        required_roles=("support",),
        num_rules=6,
        rule_seconds=6 * SECONDS_PER_RULE,  # 360s
        support_no_english_cap=None,
        scenario_error_counts=(4, 6),
        points_per_scenario_error=0.35,
        scenario_seconds=10 * SECONDS_PER_SCENARIO_ERROR,  # 500s (200s + 300s)
        scenario_complexity="complex",
        staff_command_count=2,
        points_per_staff_command=1.0,
        staff_cases=(
            StaffCaseSpec(
                title="Tình huống STAFF 1",
                sub_questions=(StaffSubQuestionSpec("a", 1.0, "Xử lý trọng tâm"),),
            ),
            StaffCaseSpec(
                title="Tình huống STAFF 2",
                sub_questions=(
                    StaffSubQuestionSpec("a", 0.5, "Phản ứng ban đầu"),
                    StaffSubQuestionSpec("b", 0.5, "Phân tích & ưu tiên"),
                    StaffSubQuestionSpec("c", 1.0, "Giải quyết nâng cao / gài bẫy"),
                ),
            ),
        ),
        staff_seconds=540,
        staff_is_optional_reserve=False,
    )


def build_md_exam_config() -> ExamModeConfig:
    """Bài thi M.D (10đ chính + 5đ dự phòng): 20 luật (5đ) + 2 TH/10 lỗi (5đ) + Dự phòng (5đ)."""
    th1 = random.choice((3, 4))
    th2 = 10 - th1  # 7 or 6 -> always totals 10 errors (5.0 pts)
    return ExamModeConfig(
        mode_key="md",
        display_name="Thi thử M.D",
        required_roles=("support",),
        num_rules=20,
        rule_seconds=20 * SECONDS_PER_RULE,  # 1200s
        support_no_english_cap=None,
        scenario_error_counts=(th1, th2),
        points_per_scenario_error=0.5,
        scenario_seconds=10 * SECONDS_PER_SCENARIO_ERROR,  # 500s
        scenario_complexity="tiered",
        staff_command_count=1,
        points_per_staff_command=1.0,
        staff_cases=(
            StaffCaseSpec(
                title="Tình huống STAFF chuyên sâu (Dự phòng)",
                sub_questions=(
                    StaffSubQuestionSpec("a", 1.0, "Phản ứng"),
                    StaffSubQuestionSpec("b", 1.0, "Phân tích"),
                    StaffSubQuestionSpec("c", 1.0, "Xử lý"),
                    StaffSubQuestionSpec("d", 1.0, "Biến cố / Gài bẫy"),
                ),
            ),
        ),
        staff_seconds=420,
        staff_is_optional_reserve=True,
    )


def build_practice_exam_config(
    num_rules: int,
    num_scenarios: int,
    errors_per_scenario: int,
) -> ExamModeConfig:
    """Custom practice exam validated against bounds (0..37 rules, 0..3 scenarios, 1..10 errors)."""
    if not (0 <= num_rules <= MAX_PRACTICE_RULES):
        raise ValueError(f"Số câu luật phải từ 0 đến {MAX_PRACTICE_RULES}.")
    if not (0 <= num_scenarios <= MAX_PRACTICE_SCENARIOS):
        raise ValueError(f"Số tình huống phải từ 0 đến {MAX_PRACTICE_SCENARIOS}.")
    if num_rules == 0 and num_scenarios == 0:
        raise ValueError("Phải chọn ít nhất 1 câu luật hoặc 1 tình huống để luyện tập.")
    if num_scenarios > 0 and not (1 <= errors_per_scenario <= MAX_PRACTICE_ERRORS_PER_SCENARIO):
        raise ValueError(
            f"Số lỗi vi phạm mỗi tình huống phải từ 1 đến {MAX_PRACTICE_ERRORS_PER_SCENARIO}."
        )

    scenario_counts = tuple([errors_per_scenario] * num_scenarios)
    scenario_secs = sum(scenario_counts) * SECONDS_PER_SCENARIO_ERROR if num_scenarios > 0 else 0
    return ExamModeConfig(
        mode_key="practice",
        display_name="Luyện tập",
        required_roles=(),
        num_rules=num_rules,
        rule_seconds=num_rules * SECONDS_PER_RULE,
        support_no_english_cap=None,
        scenario_error_counts=scenario_counts,
        points_per_scenario_error=0.5,
        scenario_seconds=scenario_secs,
        scenario_complexity="standard",
        staff_command_count=0,
        points_per_staff_command=0.0,
        staff_cases=(),
        staff_seconds=0,
        staff_is_optional_reserve=False,
    )


def sample_rules(count: int, *, exclude_codes: set[str] | None = None) -> list[SampRule]:
    """Randomly sample ``count`` distinct SA-MP rules without replacement."""
    if count <= 0:
        return []
    excluded = {c.upper() for c in (exclude_codes or set())}
    pool = [r for r in SAMP_RULES if r.code.upper() not in excluded]
    if count >= len(pool):
        chosen = list(pool)
        random.shuffle(chosen)
        return chosen
    return random.sample(pool, count)


def sample_scenario_rule_sets(error_counts: tuple[int, ...]) -> list[list[SampRule]]:
    """Sample distinct SA-MP violation rules for each scenario (avoiding non-violation CK)."""
    violation_pool = [r for r in SAMP_RULES if r.code.upper() not in ("CK", "CA", "MF", "NN")]
    used: set[str] = set()
    sets: list[list[SampRule]] = []
    for count in error_counts:
        available = [r for r in violation_pool if r.code not in used]
        if len(available) < count:
            available = list(violation_pool)
        chosen = random.sample(available, min(count, len(available)))
        used.update(r.code for r in chosen)
        sets.append(chosen)
    return sets


@dataclass(frozen=True)
class ComputedExamScore:
    """Deterministic score breakdown computed in Python from AI's structured rubric JSON."""

    rule_score: float
    rule_max: float
    rule_details: list[dict[str, Any]]
    scenario_score: float
    scenario_max: float
    scenario_details: list[dict[str, Any]]
    staff_score: float
    staff_max: float
    staff_details: list[dict[str, Any]]
    total_score: float
    total_max: float
    overall_comment: str


def compute_exam_score(
    config: ExamModeConfig,
    asked_rules: list[SampRule],
    expected_scenario_codes: list[list[str]],
    rubric: dict[str, Any],
    *,
    include_staff: bool = True,
) -> ComputedExamScore:
    """Compute exact exam points in Python using strict numeric rules (prevents AI arithmetic bugs)."""
    # 1. Part 1: SA-MP Rules (+0.25 both right, +0.15 one of two right, 0 both wrong)
    raw_rules = {
        str(item.get("code", "")).strip().upper(): item
        for item in (rubric.get("rules") or [])
        if isinstance(item, dict)
    }
    rule_details: list[dict[str, Any]] = []
    rule_score = 0.0
    any_english_right = False

    for rule in asked_rules:
        rec = raw_rules.get(rule.code.upper(), {})
        eng_ok = bool(rec.get("english_ok", False))
        def_ok = bool(rec.get("definition_ok", False))
        if eng_ok:
            any_english_right = True
        if eng_ok and def_ok:
            pts = RULE_FULL_POINTS
        elif eng_ok or def_ok:
            pts = RULE_PARTIAL_POINTS
        else:
            pts = 0.0
        rule_score += pts
        rule_details.append(
            {
                "code": rule.code,
                "english": rule.english,
                "english_ok": eng_ok,
                "definition_ok": def_ok,
                "points": pts,
                "note": str(rec.get("note", "")).strip(),
            }
        )

    rule_score = round(rule_score, 2)
    if (
        config.support_no_english_cap is not None
        and asked_rules
        and not any_english_right
        and rule_score > config.support_no_english_cap
    ):
        rule_score = config.support_no_english_cap

    # 2. Part 2: SA-MP Scenarios
    raw_scenarios = {
        int(item.get("index", idx + 1)): item
        for idx, item in enumerate(rubric.get("scenarios") or [])
        if isinstance(item, dict)
    }
    scenario_details: list[dict[str, Any]] = []
    scenario_score = 0.0

    for idx, expected_codes in enumerate(expected_scenario_codes, start=1):
        rec = raw_scenarios.get(idx, {})
        expected_upper = [c.upper() for c in expected_codes]
        expected_set = set(expected_upper)
        raw_matched = [str(c).strip().upper() for c in (rec.get("matched_codes") or [])]
        matched: list[str] = []
        for code in raw_matched:
            if code in expected_set and code not in matched:
                matched.append(code)
        missing = [c for c in expected_upper if c not in matched]
        pts = round(len(matched) * config.points_per_scenario_error, 2)
        scenario_score += pts
        scenario_details.append(
            {
                "index": idx,
                "matched": matched,
                "missing": missing,
                "expected": expected_upper,
                "points": pts,
                "max_points": round(len(expected_upper) * config.points_per_scenario_error, 2),
                "note": str(rec.get("note", "")).strip(),
            }
        )

    scenario_score = round(scenario_score, 2)

    # 3. Part 3: STAFF Operations (commands + cases)
    staff_details: list[dict[str, Any]] = []
    staff_score = 0.0
    staff_max = config.max_staff_points if include_staff else 0.0

    if include_staff and (config.staff_command_count > 0 or config.staff_cases):
        raw_cmds = list(rubric.get("staff_commands") or [])
        for idx in range(config.staff_command_count):
            rec = raw_cmds[idx] if idx < len(raw_cmds) and isinstance(raw_cmds[idx], dict) else {}
            ratio = _clamp_ratio(rec.get("score_ratio", 0.0))
            pts = round(ratio * config.points_per_staff_command, 2)
            staff_score += pts
            staff_details.append(
                {
                    "label": f"Câu lệnh #{idx + 1}",
                    "points": pts,
                    "max_points": config.points_per_staff_command,
                    "note": str(rec.get("note", "")).strip(),
                }
            )

        raw_cases = list(rubric.get("staff_cases") or [])
        for c_idx, case_spec in enumerate(config.staff_cases):
            c_rec = raw_cases[c_idx] if c_idx < len(raw_cases) and isinstance(raw_cases[c_idx], dict) else {}
            raw_subs = {
                str(s.get("label", "")).strip().lower(): s
                for s in (c_rec.get("sub_scores") or [])
                if isinstance(s, dict)
            }
            for sub in case_spec.sub_questions:
                s_rec = raw_subs.get(sub.label.lower(), {})
                ratio = _clamp_ratio(s_rec.get("score_ratio", 0.0))
                pts = round(ratio * sub.points, 2)
                staff_score += pts
                prefix = f"TH{c_idx + 1} - " if len(config.staff_cases) > 1 else ""
                staff_details.append(
                    {
                        "label": f"{prefix}Ý {sub.label})",
                        "points": pts,
                        "max_points": sub.points,
                        "note": str(s_rec.get("note", "")).strip(),
                    }
                )

    staff_score = round(staff_score, 2)
    rule_max = config.max_rule_points
    scenario_max = config.max_scenario_points
    total_score = round(rule_score + scenario_score + staff_score, 2)
    total_max = round(rule_max + scenario_max + staff_max, 2)
    overall_comment = str(rubric.get("overall_comment", "")).strip()

    return ComputedExamScore(
        rule_score=rule_score,
        rule_max=rule_max,
        rule_details=rule_details,
        scenario_score=scenario_score,
        scenario_max=scenario_max,
        scenario_details=scenario_details,
        staff_score=staff_score,
        staff_max=staff_max,
        staff_details=staff_details,
        total_score=total_score,
        total_max=total_max,
        overall_comment=overall_comment,
    )


def _clamp_ratio(val: Any) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if num < 0.0:
        return 0.0
    if num > 1.0:
        return 1.0
    return num
