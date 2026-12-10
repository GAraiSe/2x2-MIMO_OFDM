# ==============================================================================
# test_flow.py — KIỂM THỬ MODULE KÊNH (chạy: cd channel && python3 test_flow.py)
# Mỗi test kiểm một tính chất LÝ THUYẾT của kênh; sai là dừng ngay (AssertionError).
# ==============================================================================

# Code: os, sys để thêm đường dẫn tới thư mục tx/ (code của thành viên 2).
import os
import sys
# Code: nạp NumPy.
import numpy as np

# Code: nạp các hàm của module kênh cần kiểm thử.
from channel_profiles import PROFILES, get_profile, adjacent_corr
from rayleigh_mimo_channel import rayleigh_mimo_channel
from awgn import ebn0_to_n0, awgn
from apply_channel import channel_freq, channel_time

# Code: tham số OFDM dùng trong test (khớp config.py: 64 sóng mang, CP 16 mẫu).
N_FFT = 64
N_CP = 16


# IFFT/FFT đơn vị + CP tối giản, CHỈ để kiểm thử kênh.
# Khi có ofdm_tx (TV2) và ofdm_rx (TV4) thì thay bằng hàm chính thức.
def _ofdm_tx(X, ncp):
    # Code: IFFT đơn vị (chia sqrt(N)) theo trục sóng mang -> tín hiệu miền thời gian.
    # Lý thuyết: OFDM = điều chế 64 ký hiệu lên 64 sóng mang trực giao bằng IFFT.
    x = np.fft.ifft(X, axis=-1, norm="ortho")
    # Code: chép ncp mẫu cuối lên đầu (chèn CP).
    # Lý thuyết: CP biến tích chập tuyến tính với kênh thành tích chập vòng, và hứng ISI.
    return np.concatenate([x[..., -ncp:], x], axis=-1) if ncp > 0 else x


def _ofdm_rx(y, ncp, n_fft):
    # Code: bỏ ncp mẫu đầu (CP) rồi FFT đơn vị -> lưới thu Y[k].
    # Lý thuyết: bỏ CP loại phần bị ISI; FFT tách lại 64 sóng mang.
    return np.fft.fft(y[..., ncp:ncp + n_fft], axis=-1, norm="ortho")


# ---------------- TEST 1: profile kênh ----------------
def test_profiles():
    # Code: duyệt cả 3 profile.
    for name in PROFILES:
        # Code: lấy độ trễ và công suất.
        d, p = get_profile(name)
        # Code: tổng công suất = 1 và trễ lớn nhất <= CP.
        # Lý thuyết: E|H|^2 = 1 (kênh không khuếch đại); N_CP >= d_max là điều kiện không ISI.
        assert np.isclose(p.sum(), 1.0) and d.max() <= N_CP
    # Code: tương quan sóng mang kề đúng con số kế hoạch ghi (0.994 / 0.855 / 1).
    # Lý thuyết: R(1) = |sum P_l e^{-j2pi d_l/N}|; kênh phẳng thì mọi sóng mang như nhau -> 1.
    assert np.isclose(adjacent_corr("main"), 0.994, atol=1e-3)
    assert np.isclose(adjacent_corr("long"), 0.855, atol=1e-3)
    assert np.isclose(adjacent_corr("flat"), 1.0)
    # Code: tên profile sai phải báo ValueError (không được âm thầm chạy sai kênh).
    try:
        get_profile("abc")
        raise AssertionError("phải báo lỗi")
    except ValueError:
        pass
    print("[OK] profile kênh (tổng công suất = 1, tương quan kề 0.994 / 0.855)")


# ---------------- TEST 2: thống kê kênh Rayleigh ----------------
def test_channel_stats():
    # Code: số khối dùng để ước lượng thống kê (càng nhiều càng chính xác).
    nb = 20_000
    # Code: sinh 2 lần với cùng seed 7.
    h1, H1, _ = rayleigh_mimo_channel("main", rng=7)
    h2, _, _ = rayleigh_mimo_channel("main", rng=7)
    # Code: kiểm shape 1 khối: h (2 thu, 2 phát, 4 tap), H (2, 2, 64).
    assert h1.shape == (2, 2, 4) and H1.shape == (2, 2, N_FFT)
    # Code: cùng seed -> cùng kênh (tái lập được).
    assert np.array_equal(h1, h2), "cùng seed phải cho cùng kênh"

    # Code: với mỗi profile, sinh 20.000 khối kênh.
    for name in PROFILES:
        h, H, _ = rayleigh_mimo_channel(name, n_blocks=nb, rng=1)
        _, p = get_profile(name)
        # Code: công suất trung bình từng tap ~ P_l (sai số <= 3%).
        # Lý thuyết: h_l ~ CN(0, P_l) => E|h_l|^2 = P_l.
        assert np.allclose(np.mean(np.abs(h) ** 2, axis=(0, 1, 2)), p, rtol=0.03), name
        # Code: công suất trung bình đáp ứng tần số ~ 1.
        # Lý thuyết: E|H[k]|^2 = sum_l P_l = 1.
        assert abs(np.mean(np.abs(H) ** 2) - 1) < 0.02, name

    # Code: lấy tất cả biên độ |H[k]| của profile chính.
    _, H, _ = rayleigh_mimo_channel("main", n_blocks=nb, rng=2)
    a = np.abs(H).ravel()
    # Code: trung bình biên độ ~ sqrt(pi)/2 = 0.8862.
    # Lý thuyết: biến Rayleigh công suất 1 có E|H| = sqrt(pi)/2 -> xác nhận đúng phân bố Rayleigh.
    assert abs(a.mean() - np.sqrt(np.pi) / 2) < 0.01, "E|H| phải ~ sqrt(pi)/2 (Rayleigh)"
    # Code: tỉ lệ fading sâu |H|^2 < 0.1 (tức yếu hơn 10 dB) ~ 1 - e^{-0.1} = 0.0952.
    # Lý thuyết: |H|^2 phân bố mũ: P(|H|^2 < x) = 1 - e^{-x}. ~9.5% thời gian kênh suy hao
    #            > 10 dB — đây là lý do SISO trên Rayleigh rất kém và cần PHÂN TẬP (SFBC + 2 Rx).
    assert abs(np.mean(a ** 2 < 0.1) - (1 - np.exp(-0.1))) < 0.005, "P(fading sâu) sai"
    # Code: ma trận hệ số tương quan giữa 4 liên kết H11, H12, H21, H22 tại sóng mang 0.
    C = np.abs(np.corrcoef(H[:, :, :, 0].reshape(nb, 4).T))
    # Code: các phần tử ngoài đường chéo ~ 0.
    # Lý thuyết: 4 liên kết độc lập => phân tập bậc Nt x Nr = 4 (xác suất cả 4 cùng fade sâu rất nhỏ).
    assert np.max(C - np.eye(4)) < 0.03, "4 liên kết phải độc lập"
    print(f"[OK] thống kê kênh (E|H| = {a.mean():.4f} ~ 0.8862, 4 liên kết độc lập)")


# ---------------- TEST 3: tương quan theo tần số ----------------
def test_freq_corr():
    for name in PROFILES:
        # Code: sinh 20.000 khối kênh.
        _, H, _ = rayleigh_mimo_channel(name, n_blocks=20_000, rng=3)
        # Code: ước lượng |E[H[k] H*[k+1]]| / E|H|^2 từ dữ liệu.
        # Lý thuyết: hệ số tương quan giữa hai sóng mang kề — đo mức "H[2p] ~ H[2p+1]" mà SFBC cần.
        rho = np.abs(np.mean(H[..., :-1] * np.conj(H[..., 1:]))) / np.mean(np.abs(H) ** 2)
        # Code: so với công thức lý thuyết, sai số < 0.01.
        assert abs(rho - adjacent_corr(name)) < 0.01, name
    print("[OK] tương quan hai sóng mang kề khớp lý thuyết")


# ---------------- TEST 4: nhiễu AWGN ----------------
def test_awgn():
    # Code: Eb/N0 = 10 dB -> N0 = 1/(4*10) = 0.025.
    n0 = ebn0_to_n0(10.0)
    assert np.isclose(n0, 1 / 40)
    # Code: 0 dB -> 0.25; 20 dB -> 0.0025.
    assert np.allclose(ebn0_to_n0([0, 20]), [0.25, 0.0025])
    # Code: sinh 2000 x 64 mẫu nhiễu, và FFT đơn vị của nó.
    w = awgn((2000, N_FFT), n0, rng=4)
    W = np.fft.fft(w, axis=-1, norm="ortho")
    # Code: công suất nhiễu miền thời gian ~ N0.
    assert abs(np.mean(np.abs(w) ** 2) / n0 - 1) < 0.01, "E|n|^2 phải = N0"
    # Code: công suất nhiễu sau FFT ~ N0.
    # Lý thuyết: FFT "ortho" là phép biến đổi unita (định lý Parseval) -> giữ nguyên phương sai.
    assert abs(np.mean(np.abs(W) ** 2) / n0 - 1) < 0.01, "sau FFT ortho vẫn = N0"
    # Code: phương sai phần thực ~ phần ảo.
    # Lý thuyết: nhiễu phức đối xứng tròn, mỗi trục I/Q mang N0/2.
    assert abs(np.var(w.real) / np.var(w.imag) - 1) < 0.02, "I/Q mỗi trục N0/2"
    # Code: N0 = 0 -> không có nhiễu.
    assert np.all(awgn((3,), 0.0) == 0)
    print("[OK] AWGN (N0 = 1/(4 gamma_b), phương sai N0 ở cả hai miền)")


# ---------------- TEST 5: miền thời gian vs miền tần số ----------------
def _compare_domains(profile, ncp, n_blocks=8, seed=5):
    """Nối n_blocks khối OFDM qua CÙNG một kênh (miền thời gian) rồi so với H[k] X[k]."""
    # Code: bộ sinh ngẫu nhiên có seed.
    rng = np.random.default_rng(seed)
    # Code: sinh 1 kênh, giữ cố định cho cả chuỗi khối.
    h, H, d = rayleigh_mimo_channel(profile, rng=rng)
    # Code: dữ liệu ngẫu nhiên trên lưới (khối, anten phát, sóng mang).
    X = (rng.standard_normal((n_blocks, 2, N_FFT))
         + 1j * rng.standard_normal((n_blocks, 2, N_FFT))) / np.sqrt(2)
    # Code: IFFT + CP rồi nối các khối thành chuỗi liên tục cho mỗi anten.
    x = np.moveaxis(_ofdm_tx(X, ncp), 0, -2).reshape(2, -1)      # (NT, n_blocks*(N+CP))
    # Code: cho chuỗi qua kênh bằng TÍCH CHẬP THẬT (không nhiễu).
    y = channel_time(x, h, d)
    # Code: cắt thành khối, bỏ CP, FFT -> Y theo cách "vật lý".
    Y_t = _ofdm_rx(np.moveaxis(y.reshape(2, n_blocks, -1), 1, 0), ncp, N_FFT)
    # Code: tính Y theo mô hình rút gọn Y[k] = H[k] X[k].
    Y_f = channel_freq(X, H[None])
    # Code: sai lệch giữa hai cách (bỏ khối đầu vì không có khối trước gây ISI).
    err = np.abs(Y_t - Y_f)[1:]                 # bỏ khối đầu (không có khối trước gây ISI)
    # Code: NMSE = năng lượng sai lệch / năng lượng tín hiệu.
    nmse = np.sum(err ** 2) / np.sum(np.abs(Y_f[1:]) ** 2)
    # Code: trả về sai lệch lớn nhất và NMSE theo dB.
    return err.max(), 10 * np.log10(nmse + 1e-300)


def test_time_vs_freq():
    # Code: CP = 16 >= trễ lớn nhất của cả 3 profile -> hai cách phải trùng tới sai số máy tính.
    # Lý thuyết: có CP đủ dài thì tích chập tuyến tính == tích chập vòng trên phần hữu ích,
    #            DFT(tích chập vòng) = tích từng điểm => Y[k] = H[k] X[k] CHÍNH XÁC.
    for name in PROFILES:
        e, _ = _compare_domains(name, N_CP)
        assert e < 1e-12, f"{name}: CP đủ dài thì hai miền phải trùng ({e:.1e})"
    # Code: CP = 2 < 3 (main) và CP = 8 < 15 (long) -> phải lệch rõ.
    # Lý thuyết: CP ngắn -> ISI từ khối trước + mất trực giao giữa sóng mang (ICI).
    e1, n1 = _compare_domains("main", 2)
    e2, n2 = _compare_domains("long", 8)
    assert e1 > 1e-3 and e2 > 1e-3, "CP ngắn hơn trễ lớn nhất thì phải lệch"
    print(f"[OK] miền thời gian = miền tần số khi CP = {N_CP} (sai lệch < 1e-12); "
          f"CP ngắn -> NMSE {n1:.1f} dB / {n2:.1f} dB")


# ---------------- TEST 6: nối với code phát của thành viên 2 ----------------
def test_with_tx():
    """Nối với code TV2 (tx/): bit -> 16QAM -> SFBC -> IFFT+CP -> kênh -> bỏ CP+FFT -> y = G s."""
    # Code: thêm thư mục ../tx vào đường dẫn import.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tx"))
    # Code: nạp 3 hàm của thành viên 2.
    from gen_bit import gen_bit
    from qam16_mod import qam16_mod
    from sfbc_encode import sfbc_encode

    # Code: 256 bit -> 64 ký hiệu 16-QAM (Es = 1).
    s = qam16_mod(gen_bit(N_FFT * 4, rng=2026))
    # Code: mã hóa SFBC -> lưới phát X (2 anten, 64 sóng mang), đã nhân 1/sqrt(2).
    X = sfbc_encode(s)                                   # (2, 64), đã gồm 1/sqrt(2)
    # Code: sinh 1 kênh 2x2.
    h, H, d = rayleigh_mimo_channel("main", rng=2026)
    # Code: IFFT + CP -> tích chập thật -> bỏ CP + FFT.
    Y = _ofdm_rx(channel_time(_ofdm_tx(X, N_CP), h, d), N_CP, N_FFT)
    # Code: phải bằng mô hình miền tần số.
    assert np.allclose(Y, channel_freq(X, H)), "khác mô hình miền tần số"

    # Hệ tương đương cho từng cặp (a, b) = (2p, 2p+1), kế hoạch mục 2.3 — đầu vào cho TV4
    for p in range(N_FFT // 2):
        # Code: chỉ số 2 sóng mang của cặp SFBC thứ p.
        a, b = 2 * p, 2 * p + 1
        # Code: ma trận kênh 2x2 tại sóng mang a và b (dùng ĐÚNG kênh từng sóng mang).
        Ha, Hb = H[:, :, a], H[:, :, b]
        # Code: vector quan sát y = [Y1[a], Y2[a], Y1*[b], Y2*[b]].
        # Lý thuyết: lấy LIÊN HỢP ở sóng mang b để biến s1*, s2* thành s1, s2 -> hệ tuyến tính theo s.
        y = np.array([Y[0, a], Y[1, a], np.conj(Y[0, b]), np.conj(Y[1, b])])
        # Code: ma trận kênh tương đương G (4x2) của kế hoạch mục 2.3.
        # Lý thuyết: SFBC Alamouti: anten 1 phát [s1, -s2*], anten 2 phát [s2, s1*] trên (a, b)
        #            => y = G s + n. 4 phương trình, 2 ẩn = phân tập bậc 4.
        G = np.array([[Ha[0, 0], Ha[0, 1]],
                      [Ha[1, 0], Ha[1, 1]],
                      [np.conj(Hb[0, 1]), -np.conj(Hb[0, 0])],
                      [np.conj(Hb[1, 1]), -np.conj(Hb[1, 0])]]) / np.sqrt(2)
        # Code: kiểm y == G s chính xác (không nhiễu) -> kênh + SFBC ghép đúng, MMSE dựa trên G này.
        assert np.allclose(y, G @ s[a:b + 1]), f"cặp {p}: y != G s"
    print("[OK] nối với tx/: bit -> SFBC -> kênh 2x2 miền thời gian -> y = G s đúng trên 32 cặp")


# ---------------- TEST 7: hàm kênh theo giao diện main.py ----------------
def test_main_interface():
    """Hàm rayleigh_awgn_channel theo hợp đồng giao diện của main.py."""
    # Code: nạp hàm kênh mà main.py dùng.
    from rayleigh_awgn_channel import rayleigh_awgn_channel
    # Code: seed + kích thước: 50 khối, mỗi khối 80 mẫu.
    rng = np.random.default_rng(8)
    n, blk = 50, N_FFT + N_CP
    # Code: lưới phát ngẫu nhiên (2 anten, 50 khối, 64 sóng mang).
    X = (rng.standard_normal((2, n, N_FFT)) + 1j * rng.standard_normal((2, n, N_FFT))) / 2
    # Code: IFFT + CP, nối thành chuỗi (2, 50*80) như đầu ra ofdm_mod của main.py.
    x = _ofdm_tx(X, N_CP).reshape(2, n * blk)                    # (2, n*(N+CP)) như ofdm_mod
    for name in PROFILES:
        d, p = get_profile(name)
        # Code: SNR = 300 dB -> nhiễu ~ 0 (coi như không nhiễu).
        y, H = rayleigh_awgn_channel(x, 300.0, N_FFT, len(d), N_CP, tuple(d), tuple(p), rng=1)
        # Code: shape đúng giao diện: y (2, 4000), H (2, 2, 50, 64).
        assert y.shape == (2, n * blk) and H.shape == (2, 2, n, N_FFT), (y.shape, H.shape)
        # Code: bỏ CP + FFT.
        Y = _ofdm_rx(y.reshape(2, n, blk), N_CP, N_FFT)
        # Code: Y == H·X trên mọi khối — dù mỗi khối có kênh riêng và có đuôi khối trước đè vào CP.
        # Lý thuyết: CP đủ dài hứng hết ISI của khối trước -> phần hữu ích sạch.
        assert np.allclose(Y, np.einsum("ijnk,jnk->ink", H, X), atol=1e-9), name
    # CP ngắn hơn trễ lớn nhất -> phải có ISI từ khối trước (overlap-add)
    d, p = get_profile("long")
    # Code: chèn CP chỉ 8 mẫu, trong khi trễ lớn nhất 15.
    x8 = _ofdm_tx(X, 8).reshape(2, -1)
    y, H = rayleigh_awgn_channel(x8, 300.0, N_FFT, 4, 8, tuple(d), tuple(p), rng=1)
    Y = _ofdm_rx(y.reshape(2, n, -1), 8, N_FFT)
    # Code: phải lệch rõ khỏi H·X.
    # Lý thuyết: ISI + ICI làm hỏng mô hình Y = HX -> vai trò sống còn của CP.
    assert np.max(np.abs(Y - np.einsum("ijnk,jnk->ink", H, X))) > 1e-3, "CP ngắn phải có ISI"
    # nhiễu: phương sai = 10^(-snr/10); tái lập được qua np.random.seed như main.py
    # Code: phát toàn 0 qua kênh với SNR = 16.02 dB -> thu được chỉ có nhiễu.
    y0, _ = rayleigh_awgn_channel(np.zeros((2, 500 * blk)), 16.02, N_FFT, 4, N_CP, rng=2)
    # Code: công suất đo được ~ N0 = 10^(-1.602) (= Eb/N0 10 dB với 16-QAM).
    # Lý thuyết: N0 = Es / (Es/N0), Es = 1; nhiễu không phụ thuộc kênh.
    assert abs(np.mean(np.abs(y0) ** 2) / 10 ** (-1.602) - 1) < 0.02
    # Code: hai lần chạy sau cùng np.random.seed(5) phải ra y và H giống hệt.
    np.random.seed(5); a = rayleigh_awgn_channel(x, 10.0)
    np.random.seed(5); b = rayleigh_awgn_channel(x, 10.0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), "phải tái lập theo np.random.seed"
    print("[OK] rayleigh_awgn_channel đúng giao diện main.py (shape, Y = H·X, ISI khi CP ngắn, N0, seed)")


# ---------------- In bảng quy đổi và ví dụ kênh (cho báo cáo) ----------------
def run_flow():
    print("\nQuy đổi Eb/N0 -> N0 (Es = 1, 16-QAM):")
    print("  Eb/N0 (dB) | Es/N0 (dB) |     N0")
    # Code: in N0 tương ứng từng mức Eb/N0 từ 0 đến 25 dB, bước 2.5 dB.
    # Lý thuyết: Es/N0 = Eb/N0 + 10log10(4) = Eb/N0 + 6.02 dB.
    for e in np.arange(0, 25.1, 2.5):
        print(f"     {e:5.1f}   |   {e + 6.02:5.2f}    | {ebn0_to_n0(e):.4e}")
    # Code: in một hiện thực kênh mẫu: kích thước h, H và độ trễ.
    h, H, d = rayleigh_mimo_channel("main", rng=2026)
    print(f"\nKênh 'main': h {h.shape}, H {H.shape}, trễ {d.tolist()}")
    # Code: biên độ |H11[k]| ở 8 sóng mang đầu — thấy kênh thay đổi CHẬM theo k (tương quan cao).
    print("|H11[k]| 8 bin đầu:", np.round(np.abs(H[0, 0, :8]), 3))


# Code: chạy lần lượt các test khi gọi "python3 test_flow.py".
if __name__ == "__main__":
    test_profiles()
    test_channel_stats()
    test_freq_corr()
    test_awgn()
    test_time_vs_freq()
    test_with_tx()
    test_main_interface()
    run_flow()
    print("\nTất cả test đạt.")
