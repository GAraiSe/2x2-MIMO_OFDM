# ==============================================================================
# channel_profiles.py — PROFILE CÔNG SUẤT TRỄ (Power Delay Profile, PDP)
# Lý thuyết chung: kênh vô tuyến đa đường = nhiều bản sao tín hiệu đến máy thu theo
# các đường khác nhau (phản xạ, tán xạ). Mỗi đường là 1 "tap", có độ trễ d_l (mẫu)
# và công suất trung bình P_l. Bộ (d_l, P_l) gọi là PDP, quyết định kênh chọn lọc
# tần số mạnh hay yếu.
# ==============================================================================

# Code: nạp thư viện tính toán mảng NumPy, đặt tên ngắn là np.
import numpy as np


# Code: bảng 3 profile kênh, mỗi profile gồm danh sách độ trễ và công suất của các tap.
# Lý thuyết: tổng công suất các tap = 1  =>  E|H[k]|^2 = 1, tức kênh KHÔNG tự khuếch đại
#            hay làm suy hao trung bình tín hiệu; SNR thu trung bình bằng SNR phát danh định.
PROFILES = {
    # Code: kênh chính — 4 tap liên tiếp trễ 0,1,2,3 mẫu, mỗi tap 1/4 công suất.
    # Lý thuyết: trễ lớn nhất 3 mẫu << N_FFT = 64 -> kênh thay đổi chậm theo tần số,
    #            hai sóng mang kề gần như cùng kênh (tương quan 0.994).
    "main": {"delays": [0, 1, 2, 3],   "powers": [0.25, 0.25, 0.25, 0.25]},
    # Code: kênh phẳng — chỉ 1 tap tại trễ 0, công suất 1.
    # Lý thuyết: không có đa đường => H[k] như nhau trên mọi sóng mang (fading phẳng);
    #            dùng làm đối chứng: SFBC trực giao hoàn toàn, MMSE == ZF, phân tập bậc 4.
    "flat": {"delays": [0],            "powers": [1.0]},
    # Code: kênh trễ lớn — 4 tap cách nhau 5 mẫu (trễ lớn nhất 15).
    # Lý thuyết: trải trễ lớn -> băng thông kết hợp nhỏ -> kênh chọn lọc tần số mạnh,
    #            hai sóng mang kề lệch nhau đáng kể (tương quan 0.855) -> thử độ bền của SFBC.
    "long": {"delays": [0, 5, 10, 15], "powers": [0.25, 0.25, 0.25, 0.25]},
    # tên khớp config.CHANNEL_PROFILES của main.py
}


# Code: hàm lấy profile theo tên, trả về 2 mảng (độ trễ, công suất).
def get_profile(name="main"):
    """Trả về (delays, powers): độ trễ tap (mẫu) và công suất tap đã chuẩn hóa tổng = 1."""
    # Code: báo lỗi nếu tên profile không có trong bảng (tránh chạy nhầm kênh).
    if name not in PROFILES:
        raise ValueError(f"profile phải là một trong {list(PROFILES)}")
    # Code: chuyển danh sách độ trễ sang mảng số nguyên.
    # Lý thuyết: độ trễ tính bằng số MẪU (bội của chu kỳ lấy mẫu Ts) — mô hình kênh rời rạc.
    delays = np.asarray(PROFILES[name]["delays"], dtype=int)
    # Code: chuyển danh sách công suất sang mảng số thực.
    powers = np.asarray(PROFILES[name]["powers"], dtype=float)
    # Code: chia cho tổng để chắc chắn tổng công suất = 1.
    # Lý thuyết: chuẩn hóa E[sum_l |h_l|^2] = 1 (kênh không thay đổi năng lượng trung bình).
    return delays, powers / powers.sum()


# Code: hàm tính độ tương quan lý thuyết giữa hai sóng mang cách nhau dk.
def adjacent_corr(name="main", n_fft=64, dk=1):
    """
    Độ lớn tương quan lý thuyết giữa hai sóng mang cách nhau dk:
        |R(dk)| = |sum_l P_l exp(-j 2 pi dk d_l / N)|
    dk = 1 là cặp sóng mang của SFBC: 'main' -> 0.994, 'long' -> 0.855.
    """
    # Code: lấy độ trễ và công suất của profile.
    delays, powers = get_profile(name)
    # Code: tính |sum_l P_l * e^{-j 2 pi dk d_l / N}|.
    # Lý thuyết: hàm tương quan tần số R(dk) = E[H[k] H*[k+dk]] chính là biến đổi Fourier
    #            của PDP. Trải trễ càng lớn thì R giảm càng nhanh theo dk (băng thông kết hợp
    #            nhỏ). SFBC giả thiết H[2p] ~ H[2p+1], nên R(1) càng gần 1 càng tốt.
    return float(np.abs(np.sum(powers * np.exp(-2j * np.pi * dk * delays / n_fft))))
