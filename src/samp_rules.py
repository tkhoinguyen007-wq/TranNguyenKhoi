"""Official GTA-AE SA-MP rules catalog, exam mode specifications, and deterministic scoring."""

from __future__ import annotations

import random
from collections.abc import Sequence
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


@dataclass(frozen=True)
class GtaAeCommand:
    """Verified in-game command on the GTA-AE SA-MP server."""

    command: str
    meaning: str
    category: str


# Verified GTA-AE server commands transcribed from official STAFF command lists (0 bytes on Gist)
GTA_AE_COMMANDS: tuple[GtaAeCommand, ...] = (
    # Nhà cửa & Tủ đồ
    GtaAeCommand("/khoanha", "Khóa hoặc mở khóa cửa nhà của mình.", "house"),
    GtaAeCommand("/setrentable", "Bật/tắt chế độ cho người khác thuê nhà.", "house"),
    GtaAeCommand("/setrent", "Chỉnh giá tiền thuê nhà.", "house"),
    GtaAeCommand("/evict", "Mời một người cụ thể ra khỏi nhà.", "house"),
    GtaAeCommand("/evictall", "Mời toàn bộ người đang ở ra khỏi nhà.", "house"),
    GtaAeCommand("/bannhatoi", "Bán nhà của mình.", "house"),
    GtaAeCommand("/ringbell", "Bấm chuông cửa nhà người khác.", "house"),
    GtaAeCommand("/hbalance", "Xem đồ và số dư đang cất trong nhà.", "house"),
    GtaAeCommand("/hdeposit", "Cất đồ/tiền vào trong nhà.", "house"),
    GtaAeCommand("/hwithdraw", "Lấy đồ/tiền từ trong nhà ra.", "house"),
    GtaAeCommand("/home", "Xem vị trí ngôi nhà của mình trên bản đồ.", "house"),
    GtaAeCommand("/houseinvite", "Mời người chơi khác vào nhà.", "house"),
    GtaAeCommand("/unrent", "Hủy bỏ việc thuê nhà đang thuê.", "house"),
    GtaAeCommand("/chetao closet", "Chế tạo tủ đồ trong nhà.", "house"),
    GtaAeCommand("/closet add", "Bỏ skin vào tủ đồ trong nhà.", "house"),
    GtaAeCommand("/closet remove", "Lấy skin từ trong tủ đồ ra.", "house"),
    # Toys, VIP, Tài xỉu, Giấy phép, Nâng cấp
    GtaAeCommand("/selltoy", "Bán toy cho người chơi khác.", "vip_misc"),
    GtaAeCommand("/toys", "Chỉnh vị trí/kích thước hoặc xóa toy.", "vip_misc"),
    GtaAeCommand("/wt", "Dùng/đeo toy nhanh.", "vip_misc"),
    GtaAeCommand("/dt [slot]", "Tắt từng toy theo thứ tự slot đang có.", "vip_misc"),
    GtaAeCommand("/dat", "Tắt toàn bộ toys đang bật.", "vip_misc"),
    GtaAeCommand("/wat", "Bật tất cả toys mình đang có.", "vip_misc"),
    GtaAeCommand("/phieucuatoi", "Xem danh sách VIP vouchers đang sở hữu.", "vip_misc"),
    GtaAeCommand("/sellvoucher", "Bán phiếu VIP voucher.", "vip_misc"),
    GtaAeCommand("/sellvip", "Bán gói VIP khi đang sử dụng.", "vip_misc"),
    GtaAeCommand("/ads", "Đăng tin quảng cáo trong game.", "vip_misc"),
    GtaAeCommand("/nextgift", "Xem thời gian còn lại để nhận quà tiếp theo.", "vip_misc"),
    GtaAeCommand("/nextpaycheck", "Xem thời gian còn lại để nhận paycheck tiếp theo.", "vip_misc"),
    GtaAeCommand("/togtaixiu", "Bật hoặc tắt hiển thị tài xỉu.", "vip_misc"),
    GtaAeCommand("/taixiu", "Đánh tài xỉu (yêu cầu nhân vật đạt Level 2 trở lên).", "vip_misc"),
    GtaAeCommand("/xemgiayphep", "Xem giấy phép lái xe của bản thân.", "vip_misc"),
    GtaAeCommand("/huygiayphep", "Xóa/hủy giấy phép lái xe.", "vip_misc"),
    GtaAeCommand("/resetupgrades", "Reset lại điểm nâng cấp nhân vật (tốn 100k SAD).", "vip_misc"),
    # VIP Chat, Điện thoại, Business (Biz)
    GtaAeCommand("/v", "Chat trên kênh VIP.", "phone_biz"),
    GtaAeCommand("/togvip", "Tắt hiển thị tin nhắn kênh VIP.", "phone_biz"),
    GtaAeCommand("/setautoreply", "Cài đặt trả lời tin nhắn điện thoại tự động.", "phone_biz"),
    GtaAeCommand("/phoneprivacy", "Bật chế độ ẩn danh số điện thoại.", "phone_biz"),
    GtaAeCommand("/vipdate", "Xem thời hạn VIP còn lại.", "phone_biz"),
    GtaAeCommand("/sdt [id]", "Kiểm tra số điện thoại của người chơi khác theo ID.", "phone_biz"),
    GtaAeCommand("/p", "Bắt máy nghe cuộc gọi điện thoại.", "phone_biz"),
    GtaAeCommand("/h", "Cúp máy điện thoại.", "phone_biz"),
    GtaAeCommand("/speakerphone", "Bật loa ngoài điện thoại.", "phone_biz"),
    GtaAeCommand("/acall [sdt]", "Gọi điện nhanh bằng số điện thoại.", "phone_biz"),
    GtaAeCommand("/phone", "Mở điện thoại (gọi điện, nhắn tin, chuyển khoản, mua xe trên market...).", "phone_biz"),
    GtaAeCommand("/binvite", "Mời người chơi khác vào doanh nghiệp (biz).", "phone_biz"),
    GtaAeCommand("/bouninvite", "Đuổi thành viên ra khỏi doanh nghiệp (biz).", "phone_biz"),
    GtaAeCommand("/bonline", "Xem danh sách thành viên biz đang online.", "phone_biz"),
    GtaAeCommand("/br", "Chat nội bộ trong doanh nghiệp (biz).", "phone_biz"),
    GtaAeCommand("/resign", "Rời khỏi doanh nghiệp (biz).", "phone_biz"),
    # Credits & Xe cộ
    GtaAeCommand("/sellcredits", "Bán credits cho người khác (yêu cầu đạt Level 3).", "vehicle"),
    GtaAeCommand("/credits", "Xem số credits hiện có.", "vehicle"),
    GtaAeCommand("/banxetoi", "Bán xe trực tiếp cho người chơi khác.", "vehicle"),
    GtaAeCommand("/raobanxe", "Đăng rao bán xe lên market.", "vehicle"),
    GtaAeCommand("/traodoixe", "Trao đổi xe với người chơi khác.", "vehicle"),
    GtaAeCommand("/unmodcar", "Tháo phụ kiện mod ra khỏi xe.", "vehicle"),
    GtaAeCommand("/deletecar", "Xóa xe vĩnh viễn.", "vehicle"),
    GtaAeCommand("/duachiakhoa", "Đưa chìa khóa cho người khác mượn xe.", "vehicle"),
    GtaAeCommand("/carkeys", "Lấy lại chìa khóa / xe đã cho mượn.", "vehicle"),
    GtaAeCommand("/xe", "Mở bảng điều khiển xe (đèn, cốp, mui xe, xem xăng).", "vehicle"),
    GtaAeCommand("/trunkput", "Cất vũ khí vào trong cốp xe.", "vehicle"),
    GtaAeCommand("/trunktake", "Lấy vũ khí từ trong cốp xe ra.", "vehicle"),
    GtaAeCommand("/doxang", "Đứng gần cây xăng để đổ xăng cho xe.", "vehicle"),
    GtaAeCommand("/dmvmenu", "Mở menu chuộc xe bị giam.", "vehicle"),
    GtaAeCommand("/pvlock", "Khóa hoặc mở khóa xe điện.", "vehicle"),
    GtaAeCommand("/mcx", "Khóa hoặc mở khóa xe công nghiệp.", "vehicle"),
    GtaAeCommand("/paintcar", "Sơn xe đặc biệt (Paintjobs) cho các dòng Elegy, Sultan, Flash, Jester, Savanna, Blade.", "vehicle"),
    # Tương tác, Boombox, Kết hôn & Tiện ích
    GtaAeCommand("/showid", "Cho người chơi khác xem thông tin nhân vật.", "social"),
    GtaAeCommand("/showbadge", "Đưa phù hiệu faction cho người khác xem.", "social"),
    GtaAeCommand("/placefirework", "Đặt và đốt pháo hoa.", "social"),
    GtaAeCommand("/datbb", "Đặt loa boombox.", "social"),
    GtaAeCommand("/editbb", "Tìm kiếm và chọn nhạc cho boombox.", "social"),
    GtaAeCommand("/tatbb", "Cất loa boombox.", "social"),
    GtaAeCommand("/cauhon", "Cầu hôn người chơi khác.", "social"),
    GtaAeCommand("/nguoilamchung", "Mời người làm chứng kết hôn.", "social"),
    GtaAeCommand("/lyhon", "Ly hôn (hoặc đến NPC nhà thờ để ly hôn).", "social"),
    GtaAeCommand("/giongnoi", "Thay đổi tên hiển thị bên trái màn hình.", "utility"),
    GtaAeCommand("/muacapdo", "Mua cấp độ và xem còn bao nhiêu EXP nữa lên level.", "utility"),
    GtaAeCommand("/hanhdong", "Sử dụng hành động (animation) trong game.", "utility"),
    GtaAeCommand("/lenhgame", "Xem danh sách các lệnh cơ bản khi mới vào game.", "utility"),
    GtaAeCommand("/nangcap armor", "Nâng cấp giáp (khi ra viện sẽ được cộng thêm giáp).", "utility"),
    GtaAeCommand("/firstaid", "Sử dụng bộ dụng cụ sơ cứu.", "utility"),
    GtaAeCommand("/skill", "Xem còn bao nhiêu lần làm job nữa thì job đó lên level job (VD: /skill 9 câu cá, /skill 12 sửa điện).", "job"),
    # Job Sửa điện, Vệ sinh, Dầu khí, Câu cá, Chữa cháy, Grab, Bán giáp, Sửa xe, Trucker
    GtaAeCommand("/timxesuadien", "Tìm xe làm Job Sửa điện (thuê xe 15k, trả xe hoàn 10k, /skill 12).", "job"),
    GtaAeCommand("/traxe", "Trả xe Job Sửa điện để nhận hoàn tiền thuê 10k.", "job"),
    GtaAeCommand("/xerac", "Tìm xe rác Job Dọn vệ sinh (thuê 30k, trả xe hoàn 30k, thoát game 10 phút mất phương tiện).", "job"),
    GtaAeCommand("/trarac", "Về bãi đỗ trả rác nhận lương Job Dọn vệ sinh.", "job"),
    GtaAeCommand("/chatthungdau", "Chất thùng dầu lên xe Bobcat (Job Vận chuyển dầu khí — 20k tiền, 20 EXP).", "job"),
    GtaAeCommand("/laythungdau", "Lấy thùng dầu xuống xe (Job Vận chuyển dầu khí).", "job"),
    GtaAeCommand("/huythungdau", "Vứt bỏ thùng dầu đang cầm (Job Vận chuyển dầu khí).", "job"),
    GtaAeCommand("/cauca", "Thả cần câu cá (Job Câu cá — /skill 9).", "job"),
    GtaAeCommand("/xemca", "Xem danh sách cá đang có trong túi (bán cá qua /map >> viec lam >> ngu dan >> vi tri ban ca).", "job"),
    GtaAeCommand("/moidoitac", "Mời đối tác cùng làm Job Chữa cháy (yêu cầu Level 4, cần 2 người, 1 người thoát sẽ hủy, 1 khu vực 33k).", "job"),
    GtaAeCommand("/chapnhan doitac", "Chấp nhận lời mời làm đối tác Job Chữa cháy.", "job"),
    GtaAeCommand("/grabduty", "Bật trạng thái on-duty cho Job Grab.", "job"),
    GtaAeCommand("/goigrab", "Gọi xe Grab khi cần di chuyển.", "job"),
    GtaAeCommand("/grab", "Chấp nhận cuộc gọi của khách Grab.", "job"),
    GtaAeCommand("/grablist", "Xem danh sách các cuộc gọi đang chờ của Job Grab.", "job"),
    GtaAeCommand("/bangiap", "Bán áo giáp cho người chơi khác (Job Người bán giáp).", "job"),
    GtaAeCommand("/lucsoat", "Lục soát người chơi (Job Người bán giáp / kiểm tra).", "job"),
    GtaAeCommand("/fix", "Sửa chữa phương tiện (Job Sửa xe).", "job"),
    GtaAeCommand("/nos", "Lắp thêm bình tăng tốc nitro cho xe (Job Sửa xe).", "job"),
    GtaAeCommand("/hyd", "Lắp thêm hệ thống thủy lực cho xe (Job Sửa xe).", "job"),
    GtaAeCommand("/cuophang", "Lấy lại hàng đã bị mất trong Job Trucker.", "job"),
    GtaAeCommand("/huybo giaohang", "Hủy chuyến giao hàng đang chạy trong Job Trucker.", "job"),
    # Gangster / Family
    GtaAeCommand("/adjust", "Di chuyển safe hoặc đổi tên safe của gangster.", "gangster"),
    GtaAeCommand("/adjust safe", "Đặt vị trí tủ safe của gangster.", "gangster"),
    GtaAeCommand("/adjustrankname", "Chỉnh sửa tên các cấp bậc (rank) trong gangster.", "gangster"),
    GtaAeCommand("/adjustdiv", "Chỉnh sửa tên bộ phận (division) trong gangster.", "gangster"),
    GtaAeCommand("/setdiv", "Cấp bộ phận (division) cho thành viên gang.", "gangster"),
    GtaAeCommand("/giverank", "Cấp chức vụ (rank) cho thành viên gang.", "gangster"),
    GtaAeCommand("/safedeposit", "Cất đồ/tiền vào tủ safe của gangster.", "gangster"),
    GtaAeCommand("/safewithdraw", "Lấy đồ/tiền từ tủ safe của gangster ra.", "gangster"),
    GtaAeCommand("/fstoregun", "Cất súng vào tủ safe của gangster.", "gangster"),
    GtaAeCommand("/fgetgun", "Lấy súng từ tủ safe của gangster ra.", "gangster"),
    GtaAeCommand("/uninvite", "Kick thành viên khỏi gang khi họ đang online.", "gangster"),
    GtaAeCommand("/takegang", "Kick thành viên khỏi gang khi họ đang offline.", "gangster"),
    GtaAeCommand("/quitfamily", "Rời khỏi gangster / family.", "gangster"),
    GtaAeCommand("/gangter", "Xem thông tin và trạng thái gangster.", "gangster"),
    GtaAeCommand("/xemthanhvien", "Xem danh sách thành viên trong gang của mình.", "gangster"),
    GtaAeCommand("/families", "Xem danh sách thành viên các gangster khác.", "gangster"),
    GtaAeCommand("/vitrispray", "Xem vị trí sơn tường của gangster.", "gangster"),
    GtaAeCommand("/tromxang", "Trộm xăng (bán xăng trộm tại cây xăng gần trụ sở cảnh sát San Fierro, đứng gần door gõ /balo để bán).", "gangster"),
)

GTA_AE_SCENARIO_SETTINGS: tuple[str, ...] = (
    "khu vực trạm xăng gần trụ sở cảnh sát San Fierro",
    "bến cảng câu cá đông người chơi vào giờ cao điểm",
    "nông trại thu hoạch của Job Nông dân",
    "bãi đào và chế tác đá quý ngoài ngoại ô",
    "khu vực trước cổng Bệnh viện trung tâm",
    "đoạn đường cao tốc nối Los Santos và San Fierro lúc giao hàng Trucker",
    "khu vực quán Bar của Simple vào buổi tối",
    "khu bãi đỗ trả rác của Job Dọn vệ sinh",
    "khu vực đấu trường Arena và bãi đậu xe phía trước",
    "khu vực sơn tường tranh chấp giữa các Gangster",
    "khu nhà dân có nhiều người thuê trọ trước cửa door",
    "khu vực trụ sở Chính phủ San Andreas",
    "bãi tập kết thùng dầu của Job Vận chuyển dầu khí",
    "khu vực nhà thờ tổ chức lễ kết hôn",
)

STAFF_TRAP_PATTERNS: tuple[str, ...] = (
    "Bẫy kiện cắt bối cảnh: một người chơi gửi ảnh cắt xén tố cáo đối phương DM/CR nhưng thực chất chính người tố cáo đã khiêu khích trước và đối phương đã /md hợp lệ.",
    "Bẫy thiên vị người quen: bạn thân hoặc thành viên cùng gang của Helper/Support nhắn tin nhờ bỏ qua hoặc trả lời thiên vị khi đang xảy ra tranh chấp với newbie.",
    "Bẫy vượt quyền hạn: sự việc liên quan đến lừa đảo giao dịch OOC, nghi vấn hacking hoặc khóa tài khoản vượt quá thẩm quyền của Helper/Support nhưng member ép xử lý ngay lập tức.",
    "Bẫy khiêu khích cảm xúc: member liên tục mỉa mai, xúc phạm trên kênh công khai nhằm dụ STAFF mất bình tĩnh và đôi co lại.",
    "Bẫy thiếu bằng chứng hai chiều: hai bên tố cáo ngược nhau gay gắt nhưng không bên nào có ảnh/video đầy đủ, đồng thời ép STAFF đứng về phía mình.",
    "Bẫy ưu tiên quá tải: cùng một lúc có newbie hỏi lệnh cơ bản, người chơi báo bug kẹt map và hai người cãi nhau gây loãng kênh /newb.",
    "Bẫy hướng dẫn sai lệnh dễ nhầm: member hỏi phân biệt hai lệnh rất dễ nhầm (như /uninvite vs /takegang, /sellvoucher vs /sellvip, /banxetoi vs /raobanxe, /hdeposit vs /safedeposit) kèm tình huống gài.",
    "Bẫy kiện ngược STAFF: member cố tình chụp lại một câu trả lời thiếu rõ ràng của STAFF để đi khiếu nại lên cấp cao đòi kỷ luật.",
)

MAX_PRACTICE_RULES = 37
MAX_PRACTICE_SCENARIOS = 3
MAX_PRACTICE_ERRORS_PER_SCENARIO = 10
MAX_PRACTICE_SUBJECTS = 6
MIN_PRACTICE_SUBJECTS = 2
SECONDS_PER_RULE = 60
SECONDS_PER_SCENARIO_ERROR = 50

RULE_FULL_POINTS = 0.25
RULE_PARTIAL_POINTS = 0.15

PRACTICE_DIFFICULTY_SPECS: dict[str, dict[str, Any]] = {
    "easy": {
        "label": "Dễ",
        "min_subjects": 2,
        "max_subjects": 2,
        "default_subjects": 2,
        "complexity": "practice_easy",
        "short_desc": "2 chủ thể · Không trộn lẫn, dễ nhận biết",
    },
    "medium": {
        "label": "Trung bình",
        "min_subjects": 3,
        "max_subjects": MAX_PRACTICE_SUBJECTS,
        "default_subjects": 3,
        "complexity": "practice_medium",
        "short_desc": "3–6 chủ thể · Có yếu tố trộn lẫn nhẹ",
    },
    "hard": {
        "label": "Khó",
        "min_subjects": 5,
        "max_subjects": MAX_PRACTICE_SUBJECTS,
        "default_subjects": 5,
        "complexity": "practice_hard",
        "short_desc": "5–6 chủ thể · Trộn lẫn nhiều tương tác phức tạp",
    },
}

# Consecutive alphabetical subject-label sequences (length >= 6 each)
SEQUENTIAL_SUBJECT_ALPHABETS: tuple[tuple[str, ...], ...] = (
    ("A", "B", "C", "D", "E", "F"),
    ("K", "L", "M", "N", "O", "P"),
    ("M", "N", "O", "P", "Q", "R"),
    ("P", "Q", "R", "S", "T", "U"),
    ("T", "U", "V", "W", "X", "Y"),
)


def normalize_practice_difficulty(raw: str | None) -> str:
    """Normalize Vietnamese/English practice difficulty into ``'easy' | 'medium' | 'hard'``."""
    cleaned = (raw or "medium").strip().lower()
    cleaned = (
        cleaned.replace("ễ", "e")
        .replace("ể", "e")
        .replace("ệ", "e")
        .replace("é", "e")
        .replace("è", "e")
        .replace("ì", "i")
        .replace("ó", "o")
        .replace("ò", "o")
        .replace("đ", "d")
    )
    if cleaned in ("de", "easy", "1"):
        return "easy"
    if cleaned in ("trung binh", "trung_binh", "tb", "medium", "vua", "2"):
        return "medium"
    if cleaned in ("kho", "hard", "3"):
        return "hard"
    raise ValueError("Mức độ phải là **Dễ**, **Trung bình** hoặc **Khó**.")


def sample_subject_labels(count: int) -> tuple[str, ...]:
    """Return ``count`` consecutive alphabetical subject labels (e.g. A..E or M..Q)."""
    clamped = max(MIN_PRACTICE_SUBJECTS, min(MAX_PRACTICE_SUBJECTS, int(count)))
    seq = random.choice(SEQUENTIAL_SUBJECT_ALPHABETS)
    return seq[:clamped]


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
    practice_difficulty: str | None = None  # "easy" | "medium" | "hard"
    scenario_subject_count: int | None = None  # 2..6 for practice scenarios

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
    *,
    difficulty: str = "medium",
    subject_count: int | None = None,
) -> ExamModeConfig:
    """Custom practice exam validated against bounds, difficulty, and subject count (2..6)."""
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

    norm_diff = normalize_practice_difficulty(difficulty)
    spec = PRACTICE_DIFFICULTY_SPECS[norm_diff]
    min_sub = int(spec["min_subjects"])
    max_sub = int(spec["max_subjects"])
    resolved_subjects = int(spec["default_subjects"]) if subject_count is None else int(subject_count)

    if num_scenarios > 0:
        if not (MIN_PRACTICE_SUBJECTS <= resolved_subjects <= MAX_PRACTICE_SUBJECTS):
            raise ValueError(
                f"Số lượng chủ thể phải từ {MIN_PRACTICE_SUBJECTS} đến {MAX_PRACTICE_SUBJECTS}."
            )
        if not (min_sub <= resolved_subjects <= max_sub):
            if norm_diff == "easy":
                raise ValueError(
                    "Mức độ **Dễ** mặc định là **2 chủ thể** (không trộn lẫn). "
                    "Muốn tăng số chủ thể hãy chọn mức **Trung bình (3–6)** hoặc **Khó (5–6)**."
                )
            if norm_diff == "medium":
                raise ValueError(
                    f"Mức độ **Trung bình** yêu cầu trên 2 chủ thể (**{min_sub} đến {max_sub} chủ thể**)."
                )
            raise ValueError(
                f"Mức độ **Khó** yêu cầu trên 4 chủ thể (**{min_sub} đến {max_sub} chủ thể**)."
            )

    scenario_counts = tuple([errors_per_scenario] * num_scenarios)
    scenario_secs = sum(scenario_counts) * SECONDS_PER_SCENARIO_ERROR if num_scenarios > 0 else 0
    diff_label = str(spec["label"])
    display = (
        f"Luyện tập ({diff_label} · {resolved_subjects} chủ thể)"
        if num_scenarios > 0
        else "Luyện tập (Ôn Luật)"
    )
    return ExamModeConfig(
        mode_key="practice",
        display_name=display,
        required_roles=(),
        num_rules=num_rules,
        rule_seconds=num_rules * SECONDS_PER_RULE,
        support_no_english_cap=None,
        scenario_error_counts=scenario_counts,
        points_per_scenario_error=0.5,
        scenario_seconds=scenario_secs,
        scenario_complexity=str(spec["complexity"]),
        staff_command_count=0,
        points_per_staff_command=0.0,
        staff_cases=(),
        staff_seconds=0,
        staff_is_optional_reserve=False,
        practice_difficulty=norm_diff,
        scenario_subject_count=resolved_subjects if num_scenarios > 0 else None,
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


def sample_scenario_rule_sets(
    error_counts: tuple[int, ...],
    *,
    complexity: str = "standard",
) -> list[list[SampRule]]:
    """Sample distinct SA-MP violation rules for each scenario, calibrated by exam tier."""
    excluded_non_scenario = {"CK", "CA", "MF", "NN"}
    violation_pool = [r for r in SAMP_RULES if r.code.upper() not in excluded_non_scenario]
    basic_pool = [r for r in violation_pool if r.tier == "basic"]
    advanced_pool = [r for r in violation_pool if r.tier == "advanced"]

    used: set[str] = set()
    sets: list[list[SampRule]] = []
    for idx, count in enumerate(error_counts):
        chosen: list[SampRule] = []
        if complexity in ("tiered", "practice_hard") and (
            complexity == "practice_hard" or (idx == len(error_counts) - 1 and count >= 5)
        ):
            # M.D Level 2 / Practice Hard: guarantee 3-4 advanced rules when error count allows
            if count >= 4:
                adv_avail = [r for r in advanced_pool if r.code not in used] or list(advanced_pool)
                adv_target = min(4, max(2, count // 2), len(adv_avail))
                chosen.extend(random.sample(adv_avail, adv_target))
        elif complexity in ("complex", "practice_medium") and count >= 3:
            # Advisors / Practice Medium: mix 1-3 advanced rules alongside basic ones
            adv_avail = [r for r in advanced_pool if r.code not in used] or list(advanced_pool)
            adv_target = min(3, max(1, count // 3), len(adv_avail))
            chosen.extend(random.sample(adv_avail, adv_target))
        elif complexity == "practice_easy":
            # Practice Easy: stick to well-known basic rules for clear recognition
            bas_avail = [r for r in basic_pool if r.code not in used] or list(basic_pool)
            chosen.extend(random.sample(bas_avail, min(count, len(bas_avail))))
        elif complexity == "standard" and idx == 0 and count <= 3:
            # Support Scenario 1: stick primarily to well-known basic rules
            bas_avail = [r for r in basic_pool if r.code not in used] or list(basic_pool)
            chosen.extend(random.sample(bas_avail, min(count, len(bas_avail))))

        chosen_codes = {r.code for r in chosen}
        remaining_needed = count - len(chosen)
        if remaining_needed > 0:
            avail = [r for r in violation_pool if r.code not in used and r.code not in chosen_codes]
            if len(avail) < remaining_needed:
                avail = [r for r in violation_pool if r.code not in chosen_codes]
            chosen.extend(random.sample(avail, min(remaining_needed, len(avail))))

        random.shuffle(chosen)
        used.update(r.code for r in chosen)
        sets.append(chosen)
    return sets


def sample_game_commands(
    count: int,
    commands: Sequence[GtaAeCommand] | None = None,
) -> list[GtaAeCommand]:
    """Randomly sample ``count`` verified GTA-AE commands across distinct categories when possible."""
    if count <= 0:
        return []
    pool = list(commands) if commands is not None else list(GTA_AE_COMMANDS)
    if not pool:
        return []
    by_cat: dict[str, list[GtaAeCommand]] = {}
    for cmd in pool:
        by_cat.setdefault(cmd.category, []).append(cmd)

    cats = list(by_cat.keys())
    random.shuffle(cats)
    chosen: list[GtaAeCommand] = []
    for cat in cats:
        if len(chosen) >= count:
            break
        chosen.append(random.choice(by_cat[cat]))

    if len(chosen) < count:
        chosen_set = {c.command for c in chosen}
        rest = [c for c in pool if c.command not in chosen_set]
        chosen.extend(random.sample(rest, min(count - len(chosen), len(rest))))
    return chosen


def sample_scenario_settings(count: int) -> list[str]:
    """Randomly sample distinct GTA-AE locations for scenarios."""
    if count <= 0:
        return []
    pool = list(GTA_AE_SCENARIO_SETTINGS)
    if count <= len(pool):
        return random.sample(pool, count)
    return [random.choice(pool) for _ in range(count)]


def sample_staff_traps(count: int) -> list[str]:
    """Randomly sample distinct realistic STAFF operational trap scenarios."""
    if count <= 0:
        return []
    pool = list(STAFF_TRAP_PATTERNS)
    if count <= len(pool):
        return random.sample(pool, count)
    return [random.choice(pool) for _ in range(count)]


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
