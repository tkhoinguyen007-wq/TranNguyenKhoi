"""Time-calibrated procedural mission generator for the 3-day event system.

Uses real server job rates (times, SAD payouts, fish rarity, and the 10/day
`/nhiemvu` cap) combined with 14 side missions to produce varied, clear,
unambiguous tasks that fit each tier's target completion time:
- easy:       3-5 minutes  (1 main job + 1 side task)
- hard:       10-45 minutes (1 main job + 1 side task)
- super_hard: 1-2 hours    (2 distinct main jobs + 1 side task)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable


DAILY_NHIEMVU_LIMIT = 10

# Fish table ordered by price (higher price = significantly lower catch rate)
COMMON_FISH: tuple[tuple[str, str], ...] = (
    ("Cá đuối", "$2,750"),
    ("Cá kèo", "$2,850"),
    ("Cá trích", "$3,250"),
    ("Cá chim", "$3,450"),
)
MEDIUM_FISH: tuple[tuple[str, str], ...] = (
    ("Cá thu", "$3,950"),
    ("Cá vàng", "$4,150"),
    ("Cá mú", "$4,450"),
)
RARE_FISH: tuple[tuple[str, str], ...] = (
    ("Cá hồi", "$4,850"),
    ("Cá ngừ", "$5,050"),
    ("Cá kiếm", "$5,850"),
)


@dataclass(frozen=True)
class GeneratedTask:
    """One procedurally generated mission objective with metadata."""

    text: str
    job_key: str
    est_minutes: float
    nhiemvu_quota: int = 0


def _fmt_sad(amount: int) -> str:
    """Format SAD currency nicely (e.g. 10000 -> '10K SAD', 125000 -> '125K SAD')."""
    if amount >= 1000 and amount % 1000 == 0:
        return f"{amount // 1000}K SAD"
    return f"{amount:,} SAD"


# ---------------------------------------------------------------------------
# Main Job Generators (11 Jobs)
# ---------------------------------------------------------------------------

def _gen_pizza(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 2 min / trip = 5K SAD
    if tier == "easy":
        trips = 2
        sad = trips * 5000
        text = rng.choice(
            [
                f"Làm Job Pizza: giao thành công {trips} chuyến bánh Pizza.",
                f"Chạy Job Pizza và kiếm đủ {_fmt_sad(sad)} tiền công giao hàng.",
                f"Hoàn thành nhanh {trips} đơn giao hàng tại Job Pizza.",
            ]
        )
        return GeneratedTask(text=text, job_key="pizza", est_minutes=4.0)

    if tier == "hard":
        trips = rng.randint(6, 13)
        sad = trips * 5000
        est = trips * 2.0
        text = rng.choice(
            [
                f"Làm Job Pizza: hoàn thành liên tiếp {trips} chuyến giao bánh.",
                f"Chạy Job Pizza và thu về tổng cộng {_fmt_sad(sad)}.",
                f"Giao thành công {trips} đơn Pizza (tương đương {_fmt_sad(sad)}).",
            ]
        )
        return GeneratedTask(text=text, job_key="pizza", est_minutes=est)

    # super_hard: 32-48 min
    trips = rng.randint(16, 24)
    sad = trips * 5000
    est = trips * 2.0
    text = rng.choice(
        [
            f"Cày Job Pizza: giao thành công tổng cộng {trips} chuyến Pizza.",
            f"Làm Job Pizza cho đến khi kiếm đủ {_fmt_sad(sad)} tiền giao bánh.",
            f"Chạy Job Pizza hoàn thành đủ {trips} lượt giao hàng ({_fmt_sad(sad)}).",
        ]
    )
    return GeneratedTask(text=text, job_key="pizza", est_minutes=est)


def _gen_nhiemvu(
    tier: str, rng: random.Random, remaining_nhiemvu: int
) -> GeneratedTask | None:
    # 10 tasks/day max; 2-point task = 3-5 min, 5-point task = ~10 min
    if tier == "easy":
        if remaining_nhiemvu < 1:
            return None
        text = rng.choice(
            [
                "Làm Job Nhiệm vụ hằng ngày: hoàn thành 1 nhiệm vụ mức 2 điểm trong `/nhiemvu`.",
                "Mở `/nhiemvu` và hoàn thành thành công 1 nhiệm vụ (loại 2 điểm).",
            ]
        )
        return GeneratedTask(text=text, job_key="nhiemvu", est_minutes=4.0, nhiemvu_quota=1)

    if tier == "hard":
        if remaining_nhiemvu < 2:
            return None
        variants: list[GeneratedTask] = []
        max_5pt = min(3, remaining_nhiemvu)
        if max_5pt >= 2:
            k5 = rng.randint(2, max_5pt)
            variants.append(
                GeneratedTask(
                    text=rng.choice(
                        [
                            f"Làm Job Nhiệm vụ hằng ngày: hoàn thành {k5} nhiệm vụ mức 5 điểm trong `/nhiemvu`.",
                            f"Mở `/nhiemvu` và cày xong {k5} nhiệm vụ loại 5 điểm (tổng {k5 * 5} điểm `/nhiemvu`).",
                        ]
                    ),
                    job_key="nhiemvu",
                    est_minutes=k5 * 10.0,
                    nhiemvu_quota=k5,
                )
            )
        max_2pt = min(4, remaining_nhiemvu)
        if max_2pt >= 3:
            k2 = rng.randint(3, max_2pt)
            variants.append(
                GeneratedTask(
                    text=f"Mở `/nhiemvu` và hoàn thành {k2} nhiệm vụ mức 2 điểm.",
                    job_key="nhiemvu",
                    est_minutes=k2 * 4.0,
                    nhiemvu_quota=k2,
                )
            )
        max_any = min(4, remaining_nhiemvu)
        k_any = rng.randint(2, max_any)
        variants.append(
            GeneratedTask(
                text=f"Làm Job Nhiệm vụ hằng ngày: hoàn thành {k_any} nhiệm vụ bất kỳ trong bảng `/nhiemvu`.",
                job_key="nhiemvu",
                est_minutes=k_any * 6.5,
                nhiemvu_quota=k_any,
            )
        )
        return rng.choice(variants)

    # super_hard: needs at least 5 remaining today (5-8 tasks, ~33-52 min)
    if remaining_nhiemvu < 5:
        return None
    k = rng.randint(5, min(8, remaining_nhiemvu))
    est = k * 6.5
    text = rng.choice(
        [
            f"Cày Job Nhiệm vụ hằng ngày: hoàn thành {k} nhiệm vụ trong bảng `/nhiemvu`.",
            f"Mở `/nhiemvu` và hoàn thành tổng cộng {k} nhiệm vụ hằng ngày bất kỳ.",
        ]
    )
    return GeneratedTask(text=text, job_key="nhiemvu", est_minutes=est, nhiemvu_quota=k)


def _gen_daukhi(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 5-7 min / trip = 10K SAD
    if tier == "easy":
        text = rng.choice(
            [
                "Làm Job Dầu khí: hoàn thành 1 chuyến giao dầu thành công.",
                "Chạy Job Dầu khí và kiếm đủ 10K SAD (1 chuyến giao thành công).",
            ]
        )
        return GeneratedTask(text=text, job_key="daukhi", est_minutes=5.0)

    if tier == "hard":
        trips = rng.randint(2, 5)
        sad = trips * 10000
        est = trips * 6.0
        text = rng.choice(
            [
                f"Làm Job Dầu khí: giao thành công {trips} chuyến dầu khí.",
                f"Chạy Job Dầu khí kiếm tổng cộng {_fmt_sad(sad)} tiền giao hàng.",
                f"Hoàn thành đủ {trips} lượt vận chuyển tại Job Dầu khí ({_fmt_sad(sad)}).",
            ]
        )
        return GeneratedTask(text=text, job_key="daukhi", est_minutes=est)

    trips = rng.randint(6, 8)
    sad = trips * 10000
    est = trips * 6.0
    text = rng.choice(
        [
            f"Cày Job Dầu khí: giao thành công {trips} chuyến dầu khí.",
            f"Làm Job Dầu khí và thu về đủ {_fmt_sad(sad)} từ các chuyến giao dầu.",
        ]
    )
    return GeneratedTask(text=text, job_key="daukhi", est_minutes=est)


def _gen_cuuhoa(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 7-8 min / run = 20K-30K SAD -> hard & super_hard only
    if tier == "easy":
        return None

    if tier == "hard":
        runs = rng.randint(2, 4)
        sad = runs * 25000
        est = runs * 7.5
        text = rng.choice(
            [
                f"Làm Job Cứu hỏa: hoàn thành {runs} lượt dập lửa cứu hỏa.",
                f"Chạy Job Cứu hỏa và kiếm đủ {_fmt_sad(sad)} tiền lương chữa cháy.",
                f"Tham gia chữa cháy thành công {runs} đợt tại Job Cứu hỏa.",
            ]
        )
        return GeneratedTask(text=text, job_key="cuuhoa", est_minutes=est)

    runs = rng.randint(5, 7)
    sad = runs * 25000
    est = runs * 7.5
    text = rng.choice(
        [
            f"Cày Job Cứu hỏa: hoàn thành tổng cộng {runs} lượt chữa cháy.",
            f"Làm Job Cứu hỏa và gom đủ {_fmt_sad(sad)} tiền công cứu hỏa.",
        ]
    )
    return GeneratedTask(text=text, job_key="cuuhoa", est_minutes=est)


def _gen_nongdan(tier: str, rng: random.Random) -> GeneratedTask | None:
    # ~7.5 min / cycle = 40K-50K SAD -> hard & super_hard only
    if tier == "easy":
        return None

    if tier == "hard":
        cycles = rng.randint(2, 4)
        sad = cycles * 45000
        est = cycles * 7.5
        text = rng.choice(
            [
                f"Làm Job Nông dân: hoàn thành đủ {cycles} chu kỳ thu hoạch.",
                f"Chạy Job Nông dân và kiếm tổng cộng {_fmt_sad(sad)}.",
                f"Hoàn thành trọn vẹn {cycles} lượt làm việc tại nông trại (Job Nông dân).",
            ]
        )
        return GeneratedTask(text=text, job_key="nongdan", est_minutes=est)

    cycles = rng.randint(5, 7)
    sad = cycles * 45000
    est = cycles * 7.5
    text = rng.choice(
        [
            f"Cày Job Nông dân: hoàn thành liên tục {cycles} chu kỳ làm nông.",
            f"Làm Job Nông dân cho đến khi thu về đủ {_fmt_sad(sad)}.",
        ]
    )
    return GeneratedTask(text=text, job_key="nongdan", est_minutes=est)


def _gen_truck(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 8-10 min / trip -> hard & super_hard only
    if tier == "easy":
        return None

    if tier == "hard":
        trips = rng.randint(2, 4)
        est = trips * 9.0
        text = rng.choice(
            [
                f"Làm Job Truck xe: vận chuyển thành công {trips} chuyến hàng.",
                f"Chạy xe tải (Job Truck xe) hoàn thành đủ {trips} chuyến giao hàng.",
            ]
        )
        return GeneratedTask(text=text, job_key="truck", est_minutes=est)

    trips = rng.randint(5, 6)
    est = trips * 9.0
    text = rng.choice(
        [
            f"Cày Job Truck xe: hoàn thành tổng cộng {trips} chuyến chở hàng đường dài.",
            f"Làm Job Truck xe và giao trót lọt đủ {trips} chuyến xe tải.",
        ]
    )
    return GeneratedTask(text=text, job_key="truck", est_minutes=est)


def _gen_grab(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 2K-3K SAD / passenger; ~9 min = 10K SAD (~4 passengers)
    if tier == "easy":
        text = rng.choice(
            [
                "Làm Job Grab: đón và chở thành công 2 lượt khách.",
                "Chạy Job Grab kiếm đủ 5K SAD tiền cước xe.",
            ]
        )
        return GeneratedTask(text=text, job_key="grab", est_minutes=4.5)

    if tier == "hard":
        sad = rng.choice([15000, 20000, 25000, 30000])
        passengers = max(6, sad // 2500)
        est = (sad / 10000) * 9.0
        text = rng.choice(
            [
                f"Làm Job Grab: chạy xe kiếm đủ {_fmt_sad(sad)} từ tiền cước khách.",
                f"Chạy Job Grab đón và trả thành công {passengers} lượt khách.",
            ]
        )
        return GeneratedTask(text=text, job_key="grab", est_minutes=est)

    sad = rng.choice([40000, 45000, 50000, 55000])
    passengers = sad // 2500
    est = (sad / 10000) * 9.0
    text = rng.choice(
        [
            f"Cày Job Grab: chạy xe thu về tổng cộng {_fmt_sad(sad)}.",
            f"Làm Job Grab và chở thành công đủ {passengers} lượt khách (tương đương ~{_fmt_sad(sad)}).",
        ]
    )
    return GeneratedTask(text=text, job_key="grab", est_minutes=est)


def _gen_cauca(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 10 min = 30 fish (~3 fish/min); higher price = much lower drop rate
    if tier == "easy":
        count = rng.randint(10, 15)
        fish_name, fish_price = rng.choice(COMMON_FISH)
        common_qty = rng.randint(2, 3)
        variants = [
            GeneratedTask(
                text=f"Làm Job Ngư dân (Câu cá): câu đủ {count} con cá bất kỳ.",
                job_key="cauca",
                est_minutes=round(count / 3.0, 1),
            ),
            GeneratedTask(
                text=f"Đi câu cá (Job Ngư dân) và câu trúng {common_qty} con {fish_name} ({fish_price}/con).",
                job_key="cauca",
                est_minutes=4.5,
            ),
        ]
        return rng.choice(variants)

    if tier == "hard":
        count = rng.choice([35, 45, 60, 75, 90])
        sad = rng.choice([120000, 150000, 180000, 220000, 250000])
        med_name, med_price = rng.choice(MEDIUM_FISH)
        med_qty = rng.randint(2, 4)
        rare_name, rare_price = rng.choice(RARE_FISH)
        variants = [
            GeneratedTask(
                text=f"Làm Job Ngư dân (Câu cá): câu đủ {count} con cá bất kỳ.",
                job_key="cauca",
                est_minutes=round(count / 3.0, 1),
            ),
            GeneratedTask(
                text=f"Chạy Job Ngư dân: câu và bán cá thu về tổng cộng {_fmt_sad(sad)}.",
                job_key="cauca",
                est_minutes=round((sad / 121800) * 10.0, 1),
            ),
            GeneratedTask(
                text=f"Đi câu cá (Job Ngư dân) và câu trúng {med_qty} con {med_name} ({med_price}/con).",
                job_key="cauca",
                est_minutes=20.0,
            ),
            GeneratedTask(
                text=f"Thử vận may tại Job Ngư dân: câu trúng ít nhất 1 con {rare_name} ({rare_price}/con — cá hiếm).",
                job_key="cauca",
                est_minutes=25.0,
            ),
        ]
        return rng.choice(variants)

    # super_hard: 33-52 min
    count = rng.choice([105, 120, 135, 150])
    sad = rng.choice([350000, 400000, 450000, 500000])
    rare_a, rare_b = rng.sample(RARE_FISH, k=2)
    rare_single, rare_single_price = rng.choice(RARE_FISH)
    rare_qty = 2 if rare_single == "Cá kiếm" else rng.randint(2, 3)
    variants = [
        GeneratedTask(
            text=f"Cày Job Ngư dân (Câu cá): câu đủ tổng cộng {count} con cá.",
            job_key="cauca",
            est_minutes=round(count / 3.0, 1),
        ),
        GeneratedTask(
            text=f"Làm Job Ngư dân: câu và bán cá kiếm đủ {_fmt_sad(sad)}.",
            job_key="cauca",
            est_minutes=round((sad / 121800) * 10.0, 1),
        ),
        GeneratedTask(
            text=f"Săn cá hiếm tại Job Ngư dân: câu trúng {rare_qty} con {rare_single} ({rare_single_price}/con).",
            job_key="cauca",
            est_minutes=45.0,
        ),
        GeneratedTask(
            text=(
                f"Sưu tập cá hiếm tại Job Ngư dân: câu trúng đồng thời "
                f"1 con {rare_a[0]} ({rare_a[1]}) và 1 con {rare_b[0]} ({rare_b[1]})."
            ),
            job_key="cauca",
            est_minutes=48.0,
        ),
    ]
    return rng.choice(variants)


def _gen_thodien(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 10-12 min / run = 20K SAD (net ~15K after 5K truck rent) -> hard & super_hard only
    if tier == "easy":
        return None

    if tier == "hard":
        runs = rng.randint(1, 3)
        sad = runs * 20000
        est = runs * 11.0
        text = rng.choice(
            [
                f"Làm Job Thợ điện: hoàn thành {runs} lượt sửa điện thành công.",
                f"Chạy Job Thợ điện và nhận tổng lương {_fmt_sad(sad)} (chưa trừ tiền thuê xe).",
            ]
        )
        return GeneratedTask(text=text, job_key="thodien", est_minutes=est)

    runs = rng.randint(4, 5)
    sad = runs * 20000
    est = runs * 11.0
    text = rng.choice(
        [
            f"Cày Job Thợ điện: hoàn thành tổng cộng {runs} lượt đi sửa điện.",
            f"Làm Job Thợ điện kiếm tổng lương {_fmt_sad(sad)} (chưa trừ tiền thuê xe).",
        ]
    )
    return GeneratedTask(text=text, job_key="thodien", est_minutes=est)


def _gen_vesinh(tier: str, rng: random.Random) -> GeneratedTask | None:
    # ~44.6 kg/min, ~149 SAD/kg; full 500kg truck ~11.5 min (~75K SAD)
    if tier == "easy":
        kg = rng.choice([150, 180, 200, 220])
        sad = round((kg * 149) / 1000) * 1000
        est = round(kg / 44.6, 1)
        text = rng.choice(
            [
                f"Làm Job Vệ sinh: thu gom đủ {kg}kg rác và trả rác nhận lương.",
                f"Chạy xe rác (Job Vệ sinh) kiếm tối thiểu {_fmt_sad(sad)} tiền công.",
            ]
        )
        return GeneratedTask(text=text, job_key="vesinh", est_minutes=est)

    if tier == "hard":
        kg = rng.choice([500, 750, 1000, 1200])
        trucks = kg // 500
        sad = round((kg * 149) / 1000) * 1000
        est = round(kg / 44.6, 1)
        choices = [
            f"Làm Job Vệ sinh: thu gom tổng cộng {kg:,}kg rác và trả rác nhận lương.",
            f"Chạy Job Vệ sinh kiếm đủ {_fmt_sad(sad)} tiền thu gom rác.",
        ]
        if kg % 500 == 0:
            choices.append(
                f"Làm Job Vệ sinh: gom đầy {trucks} xe rác (mỗi xe 500kg — tổng {kg:,}kg)."
            )
        return GeneratedTask(text=rng.choice(choices), job_key="vesinh", est_minutes=est)

    # super_hard: 1,500-2,200 kg (~34-50 min)
    kg = rng.choice([1500, 1800, 2000, 2200])
    trucks = kg // 500
    sad = round((kg * 149) / 1000) * 1000
    est = round(kg / 44.6, 1)
    choices = [
        f"Cày Job Vệ sinh: thu gom tổng cộng {kg:,}kg rác.",
        f"Làm Job Vệ sinh cho đến khi nhận đủ {_fmt_sad(sad)} tiền công gom rác.",
    ]
    if kg % 500 == 0:
        choices.append(
            f"Cày Job Vệ sinh: gom đầy {trucks} xe rác (500kg/xe — tổng {kg:,}kg rác)."
        )
    return GeneratedTask(text=rng.choice(choices), job_key="vesinh", est_minutes=est)


def _gen_daquy(tier: str, rng: random.Random) -> GeneratedTask | None:
    # 15s / raw stone; ~30 min full process (mine + wash + smelt) for ~20 stones
    if tier == "easy":
        stones = rng.randint(12, 18)
        est = round(stones * 0.25, 1)
        text = rng.choice(
            [
                f"Làm Job Khai thác đá quý: đào đủ {stones} cục đá thô tại bãi khai thác.",
                f"Đến khu khai thác và đào thành công {stones} cục đá thô.",
            ]
        )
        return GeneratedTask(text=text, job_key="daquy", est_minutes=est)

    if tier == "hard":
        full_qty = rng.choice([15, 18, 20, 24])
        raw_qty = rng.choice([50, 60, 75])
        variants = [
            GeneratedTask(
                text=(
                    f"Làm Job Khai thác đá quý: hoàn thành trọn quy trình "
                    f"(đào → rửa → nung) ra đủ {full_qty} thành phẩm đá quý."
                ),
                job_key="daquy",
                est_minutes=round(full_qty * 1.5, 1),
            ),
            GeneratedTask(
                text=f"Cày tại khu Khai thác đá quý: đào đủ {raw_qty} cục đá thô.",
                job_key="daquy",
                est_minutes=round(raw_qty * 0.25, 1),
            ),
        ]
        return rng.choice(variants)

    full_qty = rng.choice([30, 35, 40])
    text = rng.choice(
        [
            (
                f"Cày Job Khai thác đá quý: hoàn thành trọn quy trình "
                f"(đào → rửa → nung) ra đủ {full_qty} thành phẩm đá quý."
            ),
            (
                f"Làm Job Khai thác đá quý: đào, rửa và nung hoàn thiện "
                f"tổng cộng {full_qty} viên đá quý thành phẩm."
            ),
        ]
    )
    return GeneratedTask(text=text, job_key="daquy", est_minutes=round(full_qty * 1.5, 1))


# ---------------------------------------------------------------------------
# Side Mission Generators (14 Side Activities)
# ---------------------------------------------------------------------------

def _gen_side_task(tier: str, rng: random.Random) -> GeneratedTask:
    if tier == "easy":
        nb = rng.randint(1, 2)
        pool: list[tuple[str, str]] = [
            (
                "side_newbie",
                f"Trợ giúp {nb} newbie bất kỳ trên mọi nền tảng (chụp ảnh bằng chứng hỗ trợ).",
            ),
            (
                "side_bestie",
                "Chụp ảnh check-in cùng bạn thân nhất của bạn trong server.",
            ),
            (
                "side_faction",
                "Tìm và chụp ảnh chung với 1 thành viên Faction bất kỳ.",
            ),
            (
                "side_farm",
                "Tham quan và chụp ảnh check-in tại khu nông trại Job Nông dân.",
            ),
            (
                "side_mine",
                "Tham quan và chụp ảnh check-in tại địa điểm đào đá (Khai thác đá quý).",
            ),
            (
                "side_bar",
                "Ghé thăm quán BAR của Simple và chụp ảnh check-in tại đó.",
            ),
            (
                "side_gov",
                "Tham quan và chụp ảnh check-in tại trụ sở chính phủ San Andreas (lưu ý: không phải trụ sở cảnh sát SF).",
            ),
        ]
        key, text = rng.choice(pool)
        return GeneratedTask(text=text, job_key=key, est_minutes=1.0)

    if tier == "hard":
        nb = rng.randint(2, 3)
        celeb = rng.choice(
            [
                "người giàu nhất server",
                "người đẹp trai nhất server",
                "một gương mặt giàu có / nổi tiếng trong server",
            ]
        )
        pool = [
            (
                "side_newbie",
                f"Trợ giúp {nb} newbie bất kỳ trên mọi nền tảng (chụp ảnh bằng chứng hỗ trợ).",
            ),
            (
                "side_faction",
                "Gặp gỡ và chụp ảnh kỷ niệm cùng 1 thành viên Faction bất kỳ.",
            ),
            (
                "side_taixiu",
                "Tìm và chụp ảnh cùng 1 kẻ nghiện tài xỉu trong server.",
            ),
            (
                "side_celeb",
                f"Săn ảnh và chụp hình chung cùng {celeb}.",
            ),
            (
                "side_arena",
                "Tham gia và hoàn thành 1 trận đấu Arena (chụp ảnh trong/sau trận).",
            ),
            (
                "side_gov",
                "Tham quan trụ sở chính phủ San Andreas (không phải trụ sở cảnh sát SF) và chụp ảnh check-in.",
            ),
            (
                "side_mystery",
                "Khám phá và chụp ảnh một di tích bí ẩn trong Map (nơi bạn cho rằng kỳ lạ và bí ẩn).",
            ),
            (
                "side_admin",
                "Tìm đường đến khu làm việc của Admin và chụp ảnh check-in.",
            ),
            (
                "side_bar",
                "Ghé quán BAR của Simple và chụp ảnh check-in tại quầy/khu vực quán.",
            ),
            (
                "side_parachute",
                "Leo lên đỉnh tháp và thực hiện 1 cú nhảy dù từ trên đỉnh tháp xuống.",
            ),
            (
                "side_mountain",
                "Chinh phục và leo lên đỉnh núi cao nhất trên Map rồi chụp ảnh check-in.",
            ),
        ]
        key, text = rng.choice(pool)
        return GeneratedTask(text=text, job_key=key, est_minutes=4.0)

    # super_hard
    nb = rng.randint(4, 5)
    celeb = rng.choice(
        [
            "người giàu nhất server",
            "người đẹp trai nhất server",
        ]
    )
    pool = [
        (
            "side_newbie",
            f"Trợ giúp {nb} newbie bất kỳ trên mọi nền tảng (chụp đủ ảnh bằng chứng hỗ trợ).",
        ),
        (
            "side_arena",
            "Tham gia trọn vẹn 1 trận đấu Arena và chụp ảnh xác nhận.",
        ),
        (
            "side_mystery",
            "Khám phá một di tích bí ẩn trong Map (nơi bạn cho rằng kỳ lạ và bí ẩn) và chụp ảnh ghi nhận.",
        ),
        (
            "side_admin",
            "Đến khu làm việc của Admin và chụp ảnh check-in.",
        ),
        (
            "side_parachute",
            "Lên đỉnh tháp và thực hiện 1 pha nhảy dù từ trên đỉnh tháp xuống.",
        ),
        (
            "side_mountain",
            "Leo lên đỉnh núi cao nhất trong Map và chụp ảnh check-in toàn cảnh.",
        ),
        (
            "side_taixiu",
            "Tìm và chụp ảnh chung với 1 kẻ nghiện tài xỉu trong server.",
        ),
        (
            "side_celeb",
            f"Tìm và chụp ảnh chung với {celeb}.",
        ),
    ]
    key, text = rng.choice(pool)
    return GeneratedTask(text=text, job_key=key, est_minutes=5.0)


def generate_mission_tasks(
    tier: str,
    *,
    remaining_nhiemvu: int = DAILY_NHIEMVU_LIMIT,
    rng: random.Random | None = None,
) -> tuple[list[str], int]:
    """Generate a time-balanced list of mission texts and total `/nhiemvu` quota used.

    Returns ``(tasks, nhiemvu_quota)``.
    """
    r = rng or random.Random()
    rem = max(0, min(DAILY_NHIEMVU_LIMIT, remaining_nhiemvu))

    main_builders: list[Callable[[], GeneratedTask | None]] = [
        lambda: _gen_pizza(tier, r),
        lambda: _gen_nhiemvu(tier, r, rem),
        lambda: _gen_daukhi(tier, r),
        lambda: _gen_cuuhoa(tier, r),
        lambda: _gen_nongdan(tier, r),
        lambda: _gen_truck(tier, r),
        lambda: _gen_grab(tier, r),
        lambda: _gen_cauca(tier, r),
        lambda: _gen_thodien(tier, r),
        lambda: _gen_vesinh(tier, r),
        lambda: _gen_daquy(tier, r),
    ]

    side_task = _gen_side_task(tier, r)

    if tier in ("easy", "hard"):
        candidates = [task for fn in main_builders if (task := fn()) is not None]
        chosen_main = r.choice(candidates)
        return [chosen_main.text, side_task.text], chosen_main.nhiemvu_quota

    # super_hard: pick 2 distinct main jobs whose combined time fits 60-115 min (1-2h)
    best_pair: tuple[GeneratedTask, GeneratedTask] | None = None
    for _ in range(40):
        candidates = [task for fn in main_builders if (task := fn()) is not None]
        if len(candidates) < 2:
            break
        m1, m2 = r.sample(candidates, k=2)
        if m1.job_key == m2.job_key:
            continue
        if (m1.nhiemvu_quota + m2.nhiemvu_quota) > rem:
            continue
        total_est = m1.est_minutes + m2.est_minutes + side_task.est_minutes
        if 60.0 <= total_est <= 118.0:
            best_pair = (m1, m2)
            break
        if best_pair is None:
            best_pair = (m1, m2)

    if best_pair is None:
        # Guaranteed fallback (should never happen since 10 non-nhiemvu jobs exist)
        m1 = _gen_pizza("super_hard", r)
        m2 = _gen_vesinh("super_hard", r)
        assert m1 is not None and m2 is not None
        best_pair = (m1, m2)

    m1, m2 = best_pair
    total_nv_quota = m1.nhiemvu_quota + m2.nhiemvu_quota
    return [m1.text, m2.text, side_task.text], total_nv_quota
