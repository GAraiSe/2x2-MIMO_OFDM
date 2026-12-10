# ==============================================================================
# rayleigh_mimo_channel.py — SINH KÊNH RAYLEIGH ĐA ĐƯỜNG 2x2 VÀ ĐÁP ỨNG TẦN SỐ
# Lý thuyết chung: hệ 2x2 có 4 liên kết h_11, h_12, h_21, h_22 (i = anten thu,
# j = anten phát). Mỗi liên kết là một kênh đa đường L tap. Máy thu biết chính xác
# H (CSI hoàn hảo) — giả thiết của đề, không ước lượng kênh.
# ==============================================================================

# Code: nạp NumPy.
import numpy as np

# Code: nạp hàm get_profile. Hai cách import để file chạy được cả khi
#       (1) import như package từ main.py: "from channel import ..." -> dùng import tương đối ".";
#       (2) chạy test_flow.py ngay trong thư mục channel/ -> dùng import trực tiếp.
try:
    from .channel_profiles import get_profile
except ImportError:
    from channel_profiles import get_profile


# Code: hàm đổi đáp ứng xung h (miền thời gian) sang đáp ứng tần số H (miền tần số).
def freq_response(h, delays, n_fft=64):
    """
    H[..., k] = sum_l h[..., l] * exp(-j 2 pi k d_l / N)
    Tương đương FFT THÔNG THƯỜNG (không chuẩn hóa) của đáp ứng xung đệm 0 tới N mẫu.
    """
    # Code: ép h về mảng số phức.
    h = np.asarray(h, dtype=complex)
    # Code: ép độ trễ về mảng số nguyên.
    delays = np.asarray(delays, dtype=int)
    # Code: kiểm tra số hệ số tap (trục cuối của h) bằng số độ trễ.
    if h.shape[-1] != delays.size:
        raise ValueError("trục cuối của h phải bằng số tap")
    # Code: kiểm tra độ trễ nằm trong [0, N).
    # Lý thuyết: DFT N điểm chỉ biểu diễn được đáp ứng xung dài tối đa N mẫu.
    if delays.min() < 0 or delays.max() >= n_fft:
        raise ValueError("độ trễ tap phải nằm trong [0, n_fft)")
    # Code: tạo chỉ số sóng mang k = 0, 1, ..., N-1.
    k = np.arange(n_fft)
    # Code: ma trận E[l, k] = exp(-j 2 pi k d_l / N), rồi nhân h @ E để được H[..., k].
    # Lý thuyết: đây là định nghĩa DFT của đáp ứng xung thưa (chỉ khác 0 tại các d_l):
    #            H[k] = sum_n h[n] e^{-j 2 pi k n / N}. Dùng DFT THƯỜNG (không chia sqrt(N))
    #            vì khi OFDM dùng IFFT/FFT đơn vị ("ortho") thì Y[k] = H[k] X[k] + N[k]
    #            đúng với H là DFT thường của h (định lý tích chập vòng).
    return h @ np.exp(-2j * np.pi * np.outer(delays, k) / n_fft)


# Code: hàm chính — sinh hệ số kênh ngẫu nhiên cho nr x nt liên kết.
def rayleigh_mimo_channel(profile="main", n_blocks=None, nr=2, nt=2, n_fft=64, rng=None,
                          delays=None, powers=None):
    """
    Sinh kênh Rayleigh đa đường cho nr x nt liên kết (CSI lý tưởng tại máy thu).
    h_ij[l] ~ CN(0, P_l), độc lập giữa tap, liên kết và khối OFDM.
    Kênh cố định trong một khối, kể cả CP (block fading).
    Truyền delays + powers để dùng profile tuỳ ý (khi đó bỏ qua tham số profile).

    Trả về:
      h      : (nr, nt, L)      hoặc (n_blocks, nr, nt, L)
      H      : (nr, nt, n_fft)  hoặc (n_blocks, nr, nt, n_fft)   -> H[rx, tx, k]
      delays : (L,) độ trễ các tap (mẫu)
    """
    # Code: n_blocks phải là số nguyên dương (hoặc None = chỉ sinh 1 khối).
    if n_blocks is not None and (not isinstance(n_blocks, (int, np.integer)) or n_blocks <= 0):
        raise ValueError("n_blocks phải là số nguyên dương hoặc None")
    # Code: nếu không truyền delays/powers thì lấy theo tên profile.
    if delays is None and powers is None:
        delays, powers = get_profile(profile)
    # Code: ngược lại dùng delays/powers người gọi truyền vào (main.py truyền từ config.py).
    else:
        # Code: phải truyền đủ cả hai và cùng độ dài.
        if delays is None or powers is None or len(delays) != len(powers):
            raise ValueError("delays và powers phải cùng được truyền và cùng độ dài")
        # Code: ép kiểu độ trễ -> số nguyên.
        delays = np.asarray(delays, dtype=int)
        # Code: ép kiểu công suất -> số thực.
        powers = np.asarray(powers, dtype=float)
        # Code: công suất không âm; độ trễ khác nhau và không âm.
        # Lý thuyết: công suất là đại lượng >= 0; kênh nhân quả nên trễ >= 0.
        if np.any(powers < 0) or len(set(delays.tolist())) != delays.size or delays.min() < 0:
            raise ValueError("powers phải >= 0, delays phải khác nhau và không âm")
        # Code: chuẩn hóa tổng công suất = 1.
        # Lý thuyết: E|H[k]|^2 = sum_l P_l = 1 -> kênh không đổi năng lượng trung bình.
        powers = powers / powers.sum()
    # Code: tạo bộ sinh số ngẫu nhiên (rng có thể là seed số nguyên hoặc Generator có sẵn).
    # Lý thuyết: dùng seed cố định để kết quả Monte Carlo TÁI LẬP được (yêu cầu kế hoạch).
    rng = np.random.default_rng(rng)
    # Code: trục khối OFDM: có n_blocks thì thêm trục đầu, không thì bỏ.
    lead = () if n_blocks is None else (n_blocks,)
    # Code: kích thước mảng hệ số: (khối, anten thu, anten phát, tap).
    shape = lead + (nr, nt, delays.size)
    # Code: sinh g = (u + j v)/sqrt(2), với u, v ~ N(0,1) độc lập.
    # Lý thuyết: g ~ CN(0, 1) — Gauss phức đối xứng tròn, E|g|^2 = 1. Theo định lý giới hạn
    #            trung tâm, tổng rất nhiều tia tán xạ nhỏ cho hệ số Gauss phức; khi đó biên độ
    #            |g| có phân bố RAYLEIGH f(r) = 2r e^{-r^2}, pha phân bố đều -> "kênh Rayleigh".
    #            Mỗi phần tử sinh độc lập => các tap, 4 liên kết và các khối đều độc lập
    #            (anten đặt đủ xa nhau; block fading).
    g = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    # Code: nhân căn công suất từng tap: h_l = g_l * sqrt(P_l).
    # Lý thuyết: h_ij[l] ~ CN(0, P_l), tức E|h_ij[l]|^2 = P_l theo đúng PDP.
    h = g * np.sqrt(powers)
    # Code: trả về hệ số tap h, đáp ứng tần số H[rx, tx, k] (CSI cho máy thu) và độ trễ.
    # Lý thuyết: H[k] là tổng các biến Gauss phức => cũng ~ CN(0, 1) => |H[k]| cũng Rayleigh
    #            trên từng sóng mang (fading theo tần số).
    return h, freq_response(h, delays, n_fft), delays
