"""
config.py — THAM SỐ DÙNG CHUNG
Đề 8: 2x2 MIMO-OFDM | 16-QAM Gray | SFBC (Alamouti) | MMSE | kênh Rayleigh đa đường + AWGN

QUY TẮC
  1. File này là THAM SỐ. main.py và các module khác import từ đây,
     không tự khai báo lại tham số .
  2. Tên hằng số cũ (M, K_BITS, NORM_QAM16, N_TX, N_RX, NORM_MIMO, N_FFT, N_CP, N_OFDM_PER_FRAME,
     N_TAPS, EBN0_DB_RANGE, MAX_FRAMES, MIN_BIT_ERRORS, RANDOM_SEED, OUTPUT_DIR) được giữ nguyên
     để các module đang `from config import ...` không bị vỡ.
  3. Quy ước đơn vị: "khối" = 1 ký hiệu OFDM; "khung" = N_OFDM_PER_FRAME khối (1 lô Monte Carlo).
"""
import numpy as np

# ==============================================================================
# 1. ĐIỀU CHẾ & MIMO
# ==============================================================================
M = 16                               # 16-QAM vuông, mã Gray
K_BITS = int(np.log2(M))             # 4 bit / ký hiệu
NORM_QAM16 = 1.0 / np.sqrt(10.0)     # mức {±1,±3}/sqrt(10) -> Es = 1

N_TX = 2
N_RX = 2
NORM_MIMO = 1.0 / np.sqrt(N_TX)      # tổng công suất 2 anten phát = Es = 1

# ==============================================================================
# 2. OFDM
# ==============================================================================
N_FFT = 64                           # phải chẵn (ghép cặp sóng mang SFBC: (2p, 2p+1))
N_CP = 16                            # N_FFT / 4
N_OFDM_PER_FRAME = 100               # số khối OFDM / khung (mỗi khối có hiện thực kênh độc lập)

# Đại lượng dẫn xuất 
N_PAIRS = N_FFT // 2                                   # 32 cặp sóng mang / khối
BITS_PER_OFDM_BLOCK = N_FFT * K_BITS                   # 256 bit thông tin / khối
SYMS_PER_FRAME = N_OFDM_PER_FRAME * N_FFT              # 6400 ký hiệu / khung
BITS_PER_FRAME = SYMS_PER_FRAME * K_BITS               # 25600 bit / khung
CP_OVERHEAD_DB = 10 * np.log10(1 + N_CP / N_FFT)       # 0,97 dB — chỉ để ghi chú báo cáo

# ==============================================================================
# 3. KÊNH ĐA ĐƯỜNG RAYLEIGH (delays tính theo mẫu, powers có tổng = 1 trên mỗi liên kết)
# ==============================================================================
CHANNEL_PROFILES = {
    "main": {"delays": (0, 1, 2, 3),   "powers": (0.25, 0.25, 0.25, 0.25),
             "desc": "Kênh chính: 4 tap liên tiếp, công suất đều"},
    "flat": {"delays": (0,),           "powers": (1.0,),
             "desc": "Rayleigh phẳng (đối chứng: MMSE đã hiệu chỉnh == ZF, phân tập 4)"},
    "long": {"delays": (0, 5, 10, 15), "powers": (0.25, 0.25, 0.25, 0.25),
             "desc": "Chọn lọc tần số mạnh (|H[a]| và |H[b]| lệch nhau nhiều)"},
}
DEFAULT_PROFILE = "main"
N_TAPS = len(CHANNEL_PROFILES[DEFAULT_PROFILE]["delays"])   # giữ tên cũ cho module kênh

# ==============================================================================
# 4. TRỤC Eb/N0 (Eb "hữu ích": không tính năng lượng CP) — kế hoạch mục 2.2
# ==============================================================================
EBN0_DB_BASE = np.arange(0.0, 25.0 + 1e-9, 2.5)         # 0 -> 25 dB, bước 2,5 dB
EBN0_DB_EXTRA = np.array([10.5, 11.0])                  # thêm điểm kẹp ngưỡng BER = 1e-3
EBN0_DB_RANGE = np.unique(np.concatenate([EBN0_DB_BASE, EBN0_DB_EXTRA]))
BER_TARGET = 1e-3                                       # ngưỡng để nội suy Eb/N0 yêu cầu

# ==============================================================================
# 5. MONTE CARLO
# ==============================================================================
MAX_FRAMES = 500                     # trần: 500 khung = 50.000 khối OFDM mỗi điểm
MIN_FRAMES = 5                       # sàn: >= 500 hiện thực kênh độc lập trước khi cho dừng sớm
MIN_BIT_ERRORS = 300                 # dừng sớm khi CẢ lỗi bit VÀ lỗi ký hiệu đạt ngưỡng
MIN_SYM_ERRORS = 300
RANDOM_SEED = 2026                   # seed gốc; seed từng điểm suy ra từ (seed, profile, Eb/N0)
OUTPUT_DIR = "results"


# ==============================================================================
# 6. QUY ĐỔI Eb/N0 -> SNR -> PHƯƠNG SAI NHIỄU  (một chỗ duy nhất, dùng cho cả main lẫn module)
#    Es = 1 (tổng 2 anten), Eb = Es/K_BITS, N0 = phương sai nhiễu phức MỖI anten thu
#    N0 = 1 / (K_BITS * 10^(Eb/N0 / 10)).  FFT/IFFT 'ortho' => phương sai không đổi giữa 2 miền.
# ==============================================================================
def ebn0_to_snr_db(ebn0_db):
    """Es/N0 (dB) = Eb/N0 (dB) + 10*log10(K_BITS)."""
    return np.asarray(ebn0_db, dtype=float) + 10.0 * np.log10(K_BITS)


def snr_db_to_noise_var(snr_db):
    """N0 = 10^(-Es/N0_dB / 10) với Es = 1."""
    return 10.0 ** (-np.asarray(snr_db, dtype=float) / 10.0)


def ebn0_to_noise_var(ebn0_db):
    return snr_db_to_noise_var(ebn0_to_snr_db(ebn0_db))


# ==============================================================================
# 7. KIỂM TRA TÍNH HỢP LỆ & XUẤT CẤU HÌNH
# ==============================================================================
def validate_config(profile=DEFAULT_PROFILE):
    """Dừng ngay (AssertionError) nếu cấu hình mâu thuẫn — rẻ hơn nhiều so với chạy sai nhiều giờ."""
    assert N_FFT % 2 == 0, "N_FFT phải chẵn để ghép cặp sóng mang SFBC"
    assert (N_TX, N_RX) == (2, 2), "SFBC kiểu Alamouti chỉ định nghĩa cho 2 anten phát (đề này là 2x2)"
    assert M == 16 and K_BITS == 4, "Công thức lý thuyết trong main.py chỉ dành cho 16-QAM"
    assert profile in CHANNEL_PROFILES, f"Profile '{profile}' không có trong CHANNEL_PROFILES"
    p = CHANNEL_PROFILES[profile]
    d, w = np.asarray(p["delays"]), np.asarray(p["powers"], dtype=float)
    assert len(d) == len(w), "delays và powers phải cùng độ dài"
    assert abs(w.sum() - 1.0) < 1e-12, "Tổng công suất tap phải bằng 1 (E|H_ij|^2 = 1)"
    assert len(set(d.tolist())) == len(d) and d.min() >= 0, "delays phải khác nhau và không âm"
    assert N_CP >= d.max(), f"CP ({N_CP}) phải >= trễ lớn nhất ({d.max()}) để không còn ISI"
    assert d.max() < N_FFT, "trễ lớn nhất phải nhỏ hơn N_FFT"
    assert MIN_FRAMES >= 2 and MIN_FRAMES <= MAX_FRAMES, "cần 2 <= MIN_FRAMES <= MAX_FRAMES"
    assert len(EBN0_DB_RANGE) >= 2


def as_dict(profile=DEFAULT_PROFILE):
    """Bản chụp cấu hình dạng JSON (lưu cùng kết quả để chạy lại đúng thí nghiệm)."""
    p = CHANNEL_PROFILES[profile]
    return {
        "M": M, "K_BITS": K_BITS, "N_TX": N_TX, "N_RX": N_RX,
        "N_FFT": N_FFT, "N_CP": N_CP, "N_OFDM_PER_FRAME": N_OFDM_PER_FRAME,
        "profile": profile, "delays": list(p["delays"]), "powers": list(p["powers"]),
        "EBN0_DB_RANGE": [float(x) for x in EBN0_DB_RANGE], "BER_TARGET": BER_TARGET,
        "MAX_FRAMES": MAX_FRAMES, "MIN_FRAMES": MIN_FRAMES,
        "MIN_BIT_ERRORS": MIN_BIT_ERRORS, "MIN_SYM_ERRORS": MIN_SYM_ERRORS,
        "RANDOM_SEED": RANDOM_SEED,
        "eb_convention": "Eb huu ich (khong tinh nang luong CP); Es=1 tong 2 anten; N0 moi anten thu",
    }


validate_config()
