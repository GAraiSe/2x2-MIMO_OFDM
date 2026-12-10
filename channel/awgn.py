# ==============================================================================
# awgn.py — NHIỄU TRẮNG GAUSS CỘNG (AWGN) VÀ QUY ĐỔI Eb/N0 -> N0
# Lý thuyết chung: nhiễu nhiệt ở máy thu được mô hình là AWGN:
#   - Additive: cộng vào tín hiệu (y = tín hiệu qua kênh + n);
#   - White: phổ công suất phẳng => các mẫu nhiễu độc lập nhau;
#   - Gaussian: mỗi mẫu có phân bố Gauss.
# Nhiễu băng gốc phức có phương sai N0 (mỗi trục I, Q mang N0/2).
# ==============================================================================

# Code: nạp NumPy.
import numpy as np


# Code: hàm đổi Eb/N0 (dB) sang mật độ phổ nhiễu N0 (phương sai nhiễu phức).
def ebn0_to_n0(ebn0_db, bits_per_symbol=4, es=1.0):
    """
    Eb/N0 hữu ích (dB) -> N0  (kế hoạch mục 2.2).
    Eb = Es / bits_per_symbol, với 16-QAM và Es = 1:  N0 = 1 / (4 * gamma_b).
    Không tính năng lượng CP (nếu tính thì cộng 0.97 dB vào nhãn Eb/N0).
    """
    # Code: đổi dB sang tỉ số tuyến tính: gamma_b = 10^(dB/10).
    # Lý thuyết: Eb/N0 [dB] = 10 log10(Eb/N0).
    gamma_b = 10.0 ** (np.asarray(ebn0_db, dtype=float) / 10.0)
    # Code: N0 = Es / (k * gamma_b).
    # Lý thuyết: mỗi ký hiệu 16-QAM mang k = log2(16) = 4 bit => Eb = Es/4.
    #            Từ Eb/N0 = gamma_b suy ra N0 = Eb/gamma_b = Es/(4 gamma_b).
    #            Với Es = 1 (chòm sao chuẩn hóa) => N0 = 1/(4 gamma_b); Es/N0 = Eb/N0 + 6.02 dB.
    #            "Eb hữu ích": không tính năng lượng tốn cho CP (CP chỉ là bản sao).
    return es / (bits_per_symbol * gamma_b)


# Code: hàm sinh mảng nhiễu Gauss phức có phương sai N0.
def awgn(shape, n0, rng=None):
    """Nhiễu Gauss phức sqrt(N0/2) * (u + jv), u, v ~ N(0,1)  ->  E|n|^2 = N0."""
    # Code: N0 âm là vô nghĩa -> báo lỗi.
    if n0 < 0:
        raise ValueError("n0 phải >= 0")
    # Code: tạo bộ sinh số ngẫu nhiên (seed hoặc Generator).
    rng = np.random.default_rng(rng)
    # Code: n = sqrt(N0/2) * (u + j v), u, v ~ N(0,1) độc lập.
    # Lý thuyết: Var(phần thực) = Var(phần ảo) = N0/2 => E|n|^2 = N0 (nhiễu phức đối xứng tròn
    #            CN(0, N0)). Các mẫu sinh độc lập => nhiễu "trắng". Hai anten thu nhận hai
    #            chuỗi nhiễu độc lập (nhiễu nhiệt của hai mạch thu khác nhau).
    #            Vì FFT "ortho" là phép biến đổi unita (bảo toàn năng lượng), nhiễu sau FFT vẫn
    #            là CN(0, N0) độc lập trên từng sóng mang.
    return np.sqrt(n0 / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
