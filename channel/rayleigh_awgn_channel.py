# ==============================================================================
# rayleigh_awgn_channel.py — HÀM KÊNH MÀ main.py GỌI
# Ghép các phần: sinh kênh Rayleigh 2x2 -> tích chập miền thời gian -> cộng AWGN.
# Lý thuyết chung: đây là khối "Kênh" trong sơ đồ khối (kế hoạch mục 2.1):
#   x (2 anten phát, đã IFFT + CP) --[4 liên kết Rayleigh đa đường]--> (+) AWGN --> y (2 anten thu)
# ==============================================================================

# Code: nạp NumPy.
import numpy as np

# Code: nạp 3 hàm con (2 cách import: chạy như package hoặc chạy trực tiếp trong thư mục).
try:
    from .rayleigh_mimo_channel import rayleigh_mimo_channel
    from .apply_channel import channel_time
    from .awgn import awgn
except ImportError:
    from rayleigh_mimo_channel import rayleigh_mimo_channel
    from apply_channel import channel_time
    from awgn import awgn


# Code: hàm kênh theo đúng giao diện main.py quy định.
def rayleigh_awgn_channel(x, snr_db, n_fft=64, n_taps=4, n_cp=16, delays=None, powers=None, rng=None):
    """
    Hàm kênh theo HỢP ĐỒNG GIAO DIỆN của main.py:
        rayleigh_awgn_channel(x, snr_db, n_fft, n_taps[, n_cp, delays, powers]) -> (y, H)

    x      : (2, n*(n_fft+n_cp))  tín hiệu phát miền thời gian (đầu ra ofdm_mod, đã có CP)
    snr_db : Es/N0 (dB) với Es = 1  ->  N0 = 10^(-snr_db/10), nhiễu phức mỗi anten thu
    delays, powers : profile kênh; bỏ trống -> n_taps tap liên tiếp [0..n_taps-1], công suất đều
    rng    : None -> rút seed từ np.random toàn cục (main.py đã np.random.seed nên vẫn tái lập được)

    Trả về:
      y : (2, n*(n_fft+n_cp))  tín hiệu thu (tích chập thật + AWGN)
      H : (2, 2, n, n_fft)     H[i, j, n, k] = FFT thường của đáp ứng xung khối n (CSI hoàn hảo)

    Mỗi khối OFDM có một hiện thực kênh độc lập, giữ cố định trong cả khối kể cả CP.
    Đuôi tích chập của khối trước được cộng chồng vào đầu khối sau (overlap-add), nên khi
    N_CP < trễ lớn nhất sẽ thấy đúng hiện tượng ISI thật.
    """
    # Code: ép tín hiệu phát về mảng phức.
    x = np.asarray(x, dtype=complex)
    # Code: độ dài 1 khối OFDM = N_FFT + N_CP = 80 mẫu.
    # Lý thuyết: mỗi ký hiệu OFDM gồm CP (N_CP mẫu cuối chép lên đầu) + N_FFT mẫu hữu ích.
    blk = n_fft + n_cp
    # Code: x phải là mảng 2 chiều (anten, mẫu) và độ dài chia hết cho 80.
    if x.ndim != 2 or x.shape[1] % blk:
        raise ValueError(f"x phải có shape (NT, n*{blk}), nhận {x.shape}")
    # Code: nt = số anten phát (2), n = số khối OFDM trong chuỗi.
    nt, n = x.shape[0], x.shape[1] // blk

    # Code: nếu main.py không truyền profile thì dùng n_taps tap liên tiếp, công suất đều.
    if delays is None and powers is None:
        delays, powers = np.arange(n_taps), np.full(n_taps, 1.0 / n_taps)
    # Code: kiểm tra số tap khai báo khớp với số độ trễ.
    if len(delays) != n_taps:
        raise ValueError(f"n_taps = {n_taps} nhưng delays có {len(delays)} phần tử")
    # Code: không có rng -> lấy seed từ bộ sinh toàn cục np.random (main.py đã gọi np.random.seed).
    # Lý thuyết: đảm bảo mô phỏng Monte Carlo tái lập được: cùng seed -> cùng kênh, cùng nhiễu.
    if rng is None:
        rng = np.random.default_rng(np.random.randint(0, 2**31 - 1, size=4))
    # Code: có rng (seed hoặc Generator) thì dùng nó.
    else:
        rng = np.random.default_rng(rng)

    # Code: sinh n hiện thực kênh độc lập, mỗi khối OFDM 1 kênh: h (n, 2, nt, L), H (n, 2, nt, N).
    # Lý thuyết: BLOCK FADING — kênh không đổi trong 1 khối (kể cả CP), đổi độc lập giữa các
    #            khối. Lấy trung bình trên nhiều khối = lấy trung bình trên phân bố fading.
    h, H, d = rayleigh_mimo_channel(n_blocks=n, nr=2, nt=nt, n_fft=n_fft, rng=rng,
                                    delays=delays, powers=powers)          # h (n, 2, nt, L)

    # Code: d_max = trễ lớn nhất = độ dài phần "đuôi" tích chập tràn ra ngoài khối.
    dmax = int(d.max())
    # Code: cắt chuỗi x thành từng khối: (anten, n, 80) -> đổi trục thành (n, anten, 80).
    xb = x.reshape(nt, n, blk).transpose(1, 0, 2)                         # (n, nt, blk)
    # Code: đệm thêm d_max số 0 cuối mỗi khối để giữ lại toàn bộ đuôi tích chập.
    # Lý thuyết: tích chập tuyến tính khối dài 80 với kênh dài d_max+1 cho kết quả dài 80+d_max.
    xb = np.concatenate([xb, np.zeros((n, nt, dmax), dtype=complex)], axis=-1)
    # Code: tích chập từng khối với kênh CỦA KHỐI ĐÓ (không nhiễu): yb (n, 2, 80 + d_max).
    yb = channel_time(xb, h, d)                                            # (n, 2, blk + dmax)

    # Code: phần chính của mỗi khối thu = 80 mẫu đầu.
    y = yb[..., :blk].copy()
    # Code: cộng đuôi của khối trước vào d_max mẫu đầu của khối sau (overlap-add).
    # Lý thuyết: đây chính là NHIỄU LIÊN KÝ HIỆU (ISI) — tia trễ của ký hiệu trước đè lên đầu
    #            ký hiệu sau. Vì d_max <= N_CP, phần bị đè nằm gọn trong CP và bị bỏ ở máy thu
    #            => phần hữu ích sạch ISI. Nếu N_CP < d_max thì ISI lọt vào phần hữu ích -> lỗi.
    if dmax > 0:                                                           # overlap-add đuôi sang khối sau
        y[1:, :, :dmax] += yb[:-1, :, blk:]
    # Code: ghép các khối lại thành chuỗi liên tục cho mỗi anten thu: (2, n*80).
    y = y.transpose(1, 0, 2).reshape(2, n * blk)

    # Code: N0 = 10^(-SNR/10) với SNR = Es/N0 (dB), Es = 1.
    # Lý thuyết: main.py đã đổi Eb/N0 -> Es/N0 = Eb/N0 + 10log10(4); N0 cố định theo Es danh định,
    #            KHÔNG phụ thuộc hiện thực fading (fading làm SNR tức thời thay đổi — đúng bản chất).
    n0 = 10.0 ** (-float(snr_db) / 10.0)
    # Code: cộng AWGN độc lập cho 2 anten thu.
    # Lý thuyết: y = (h * x) + w, w ~ CN(0, N0) — mô hình kênh "Rayleigh + nhiễu trắng" của đề.
    y = y + awgn(y.shape, n0, rng)
    # Code: trả về tín hiệu thu y (2, n*80) và CSI H đổi trục thành (2, 2, n, N) theo main.py.
    # Lý thuyết: CSI hoàn hảo — máy thu được biết đúng H dùng để tạo y (giả thiết của đề).
    return y, H.transpose(1, 2, 0, 3)                                      # (2, 2, n, n_fft)
