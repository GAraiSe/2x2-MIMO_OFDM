# ==============================================================================
# apply_channel.py — CHO TÍN HIỆU ĐI QUA KÊNH: 2 CÁCH TƯƠNG ĐƯƠNG
#   (1) channel_freq : nhân từng sóng mang ở miền tần số   (nhanh, dùng cho sweep)
#   (2) channel_time : tích chập thật ở miền thời gian      (đúng vật lý, dùng kiểm chứng)
# Lý thuyết chung: nếu N_CP >= trễ lớn nhất thì sau "bỏ CP + FFT", tích chập tuyến tính
# trở thành tích chập vòng => Y[k] = H[k] X[k] + N[k]. Hai cách cho cùng kết quả.
# ==============================================================================

# Code: nạp NumPy.
import numpy as np

# Code: nạp hàm sinh nhiễu (2 cách import: chạy như package hoặc chạy trực tiếp trong thư mục).
try:
    from .awgn import awgn
except ImportError:
    from awgn import awgn


# Code: mô hình kênh ở miền tần số.
def channel_freq(X, H, n0=0.0, rng=None):
    """
    Mô hình tương đương sau FFT (đúng khi N_CP >= độ trễ lớn nhất):
        Y[rx, k] = sum_tx H[rx, tx, k] * X[tx, k] + N[rx, k]
    X : (NT, N) hoặc (nb, NT, N)  - lưới phát từ sfbc_encode
    H : (NR, NT, N) hoặc (nb, NR, NT, N)
    ->  Y : (NR, N) hoặc (nb, NR, N)
    """
    # Code: ép X về mảng phức (lưới phát: anten phát x sóng mang).
    X = np.asarray(X, dtype=complex)
    # Code: ép H về mảng phức (anten thu x anten phát x sóng mang).
    H = np.asarray(H, dtype=complex)
    # Code: kiểm tra số anten phát và số sóng mang của H và X khớp nhau.
    if H.shape[-2] != X.shape[-2] or H.shape[-1] != X.shape[-1]:
        raise ValueError("H phải có dạng (..., NR, NT, N) khớp với X (..., NT, N)")
    # Code: Y[r, k] = sum_t H[r, t, k] * X[t, k] (einsum = cộng theo chỉ số t).
    # Lý thuyết: mô hình MIMO trên TỪNG sóng mang: y[k] = H[k] x[k] (ma trận 2x2 nhân vector 2x1).
    #            Mỗi anten thu nhận CHỒNG tín hiệu của cả 2 anten phát -> cần SFBC + MMSE để tách.
    #            OFDM biến kênh chọn lọc tần số thành 64 kênh PHẲNG song song, không ISI.
    Y = np.einsum('...rtk,...tk->...rk', H, X)
    # Code: nếu có nhiễu (n0 > 0) thì cộng AWGN phương sai N0, ngược lại trả Y không nhiễu.
    # Lý thuyết: Y[k] = H[k] X[k] + N[k], N[k] ~ CN(0, N0) độc lập theo anten thu và sóng mang.
    return Y + awgn(Y.shape, n0, rng) if n0 > 0 else Y


# Code: mô hình kênh ở miền thời gian (tích chập tuyến tính thật).
def channel_time(x, h, delays, n0=0.0, rng=None):
    """
    Tích chập tuyến tính trong miền thời gian rồi cộng AWGN độc lập ở mỗi anten thu:
        y[rx, n] = sum_tx sum_l h[rx, tx, l] * x[tx, n - d_l] + w[rx, n]
    x : (..., NT, Ns) chuỗi mẫu phát đã chèn CP (có thể nối nhiều khối OFDM)
    h : (..., NR, NT, L) kênh giữ cố định trên cả chuỗi x
    ->  y : (..., NR, Ns)  (bỏ phần đuôi tích chập vượt quá Ns mẫu)
    """
    # Code: ép tín hiệu phát về mảng phức.
    x = np.asarray(x, dtype=complex)
    # Code: ép hệ số kênh về mảng phức.
    h = np.asarray(h, dtype=complex)
    # Code: ép độ trễ về số nguyên (đơn vị: mẫu).
    delays = np.asarray(delays, dtype=int)
    # Code: kiểm tra số anten phát và số tap khớp nhau.
    if h.shape[-2] != x.shape[-2] or h.shape[-1] != delays.size:
        raise ValueError("h phải có dạng (..., NR, NT, L) khớp với x (..., NT, Ns)")
    # Code: Ns = số mẫu của chuỗi phát.
    ns = x.shape[-1]
    # Code: tạo mảng tín hiệu thu toàn 0, kích thước (..., NR, Ns).
    y = np.zeros(x.shape[:-2] + (h.shape[-3], ns), dtype=complex)
    # Code: duyệt từng tap l có độ trễ d.
    # Lý thuyết: tích chập với đáp ứng xung thưa h[n] = sum_l h_l delta[n - d_l]
    #            = tổng các bản sao tín hiệu bị TRỄ d_l mẫu và nhân hệ số h_l (mỗi tap = 1 đường).
    for l, d in enumerate(delays):
        # Code: tạo bản sao x toàn 0 để chứa tín hiệu bị trễ.
        xs = np.zeros_like(x)
        # Code: dịch x sang phải d mẫu: xs[n] = x[n - d] (d mẫu đầu = 0).
        # Lý thuyết: đường truyền dài hơn đến muộn hơn d_l mẫu -> nguyên nhân gây ISI giữa các
        #            ký hiệu OFDM liên tiếp; CP dài >= d_max sẽ "hứng" phần chồng lấn này.
        xs[..., d:] = x[..., :ns - d]
        # Code: y[r, n] += sum_t h[r, t, l] * xs[t, n]  — cộng đóng góp của tap l từ mọi anten phát.
        # Lý thuyết: y_r[n] = sum_t (h_rt * x_t)[n]: mỗi anten thu nhận tổng tín hiệu của 2 anten
        #            phát, mỗi tín hiệu qua kênh đa đường riêng của liên kết (r, t).
        y += np.einsum('...rt,...tn->...rn', h[..., l], xs)
    # Code: cộng AWGN phương sai N0 nếu n0 > 0.
    # Lý thuyết: nhiễu cộng ở miền thời gian, mỗi mẫu CN(0, N0); vì FFT "ortho" bảo toàn
    #            năng lượng nên sau FFT phương sai trên mỗi sóng mang vẫn là N0.
    return y + awgn(y.shape, n0, rng) if n0 > 0 else y
