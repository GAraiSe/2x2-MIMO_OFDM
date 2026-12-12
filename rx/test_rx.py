# ==============================================================================
# test_rx.py — BỘ KIỂM THỬ MODULE THU
# Chạy từ thư mục gốc : python rx/test_rx.py
# Hoặc từ trong rx/   : cd rx && python test_rx.py
# Kiểm đủ: 16-QAM Gray vòng kín, FFT ortho + N0, dấu & liên hợp hàng 3-4 của G,
# kênh phẳng MMSE == ZF, kênh chọn lọc mạnh (use_approx_H) và nối trực tiếp tx/ + channel/.
# ==============================================================================

import os
import sys
import numpy as np

# Thêm thư mục gốc dự án và tx/ để chạy được từ mọi vị trí
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TX_DIR = os.path.join(ROOT_DIR, "tx")
for p in (ROOT_DIR, TX_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from rx import ofdm_demod, ofdm_rx, build_pair_system, sfbc_mmse_decode, sfbc_zf_decode, qam16_demod
from channel import rayleigh_awgn_channel, rayleigh_mimo_channel, channel_time, get_profile, ebn0_to_n0
from gen_bit import gen_bit
from qam16_mod import qam16_mod
from sfbc_encode import sfbc_encode

N_FFT = 64
N_CP = 16


def _ofdm_mod_batch(X, n_cp=N_CP):
    """IFFT đơn vị + chèn CP cho lô (2, n, 64) -> (2, n*80) để kiểm thử độc lập."""
    x = np.fft.ifft(X, axis=-1, norm="ortho")
    x_cp = np.concatenate([x[..., -n_cp:], x], axis=-1) if n_cp > 0 else x
    return x_cp.reshape(X.shape[0], -1)


def _sfbc_encode_batch(s):
    """Gọi đúng sfbc_encode của TV2 cho từng khối trong lô (n, 64) -> (2, n, 64)."""
    n_blocks, n_fft = s.shape
    X = np.empty((2, n_blocks, n_fft), dtype=complex)
    for b in range(n_blocks):
        X[:, b, :] = sfbc_encode(s[b])
    return X


# ---------------- TEST 1: Vòng kín 16-QAM Gray với tx/qam16_mod ----------------
def test_1_qam16_gray():
    idx = np.arange(16)
    all_bits = ((idx[:, None] >> np.arange(3, -1, -1)) & 1).reshape(-1).astype(np.int8)
    s = qam16_mod(all_bits)

    bits_hat, s_hat = qam16_demod(s, return_symbols=True)
    assert np.array_equal(bits_hat, all_bits), "Sai ánh xạ Gray so với tx/qam16_mod!"
    assert np.allclose(s_hat, s, atol=1e-12), "Ký hiệu quyết định cứng s_hat không khớp!"
    assert np.isclose(np.mean(np.abs(s_hat) ** 2), 1.0, atol=1e-12), "Es phải bằng 1!"

    # Kiểm giao diện trả về 1-D mặc định cho main.py
    bits_only = qam16_demod(s)
    assert bits_only.shape == (64,) and np.array_equal(bits_only, all_bits)

    # Kiểm tính đúng của 3 ngưỡng {-2, 0, +2} / sqrt(10)
    probe = np.array([-2.01, -1.99, -0.01, 0.01, 1.99, 2.01]) / np.sqrt(10.0)
    b_probe = qam16_demod(probe + 1j * probe).reshape(6, 4)
    expect_I = np.array([[0, 0], [0, 1], [0, 1], [1, 1], [1, 1], [1, 0]], dtype=np.int8)
    assert np.array_equal(b_probe[:, :2], expect_I), "Sai ngưỡng quyết định trục I!"
    assert np.array_equal(b_probe[:, 2:], expect_I), "Sai ngưỡng quyết định trục Q!"
    print("[OK] Test 1: qam16_demod khớp 100% 16 điểm Gray với tx/qam16_mod và đúng ngưỡng quyết định")


# ---------------- TEST 2: ofdm_rx (bỏ CP + FFT ortho + bảo toàn N0) ----------------
def test_2_ofdm_rx():
    assert ofdm_rx is ofdm_demod
    rng = np.random.default_rng(1)
    n_blocks = 300
    X = (rng.standard_normal((2, n_blocks, N_FFT)) + 1j * rng.standard_normal((2, n_blocks, N_FFT))) / np.sqrt(2)
    x = _ofdm_mod_batch(X, N_CP)

    Y = ofdm_demod(x, n_fft=N_FFT, n_cp=N_CP)
    assert Y.shape == (2, n_blocks, N_FFT), f"Sai shape Y: {Y.shape}"
    assert np.allclose(Y, X, atol=1e-12), "ofdm_demod không khôi phục chính xác X!"

    # Kiểm bảo toàn phương sai nhiễu N0 qua FFT ortho
    n0 = float(ebn0_to_n0(5.0))
    w = np.sqrt(n0 / 2) * (
        rng.standard_normal((2, n_blocks * (N_FFT + N_CP)))
        + 1j * rng.standard_normal((2, n_blocks * (N_FFT + N_CP)))
    )
    W = ofdm_demod(w, n_fft=N_FFT, n_cp=N_CP)
    ratio = np.mean(np.abs(W) ** 2) / n0
    assert abs(ratio - 1.0) < 0.03, f"Sai phương sai nhiễu sau FFT: đo/N0 = {ratio:.4f}"
    print(f"[OK] Test 2: ofdm_rx/ofdm_demod chuẩn shape (2, n, 64), bảo toàn N0 (đo/N0 = {ratio:.4f})")


# ---------------- TEST 3: Kiểm dấu & liên hợp trên kênh chọn lọc không nhiễu ----------------
def test_3_sign_conj_noiseless():
    # (a) Nối 1 khối trực tiếp với gen_bit -> qam16_mod -> sfbc_encode -> channel_time
    bits_1 = gen_bit(N_FFT * 4, rng=2026)
    s_1 = qam16_mod(bits_1)
    X_1 = sfbc_encode(s_1)  # (2, 64)
    h, H_1, delays = rayleigh_mimo_channel("long", rng=2026)  # H_1: (2, 2, 64)

    x_1 = _ofdm_mod_batch(X_1[:, None, :], N_CP)  # (2, 80)
    y_1 = channel_time(x_1, h, delays)
    Y_1 = ofdm_demod(y_1, n_fft=N_FFT, n_cp=N_CP)[:, 0, :]  # (2, 64)

    # Kiểm trực tiếp hệ y == G @ s trên 32 cặp sóng mang
    y_pair, G_pair = build_pair_system(Y_1[:, None, :], H_1[:, :, None, :])
    s_pair = np.stack([s_1[0::2], s_1[1::2]], axis=-1)[None, ...]
    err_sys = np.max(np.abs(y_pair - (G_pair @ s_pair[..., None])[..., 0]))
    assert err_sys < 1e-12, f"Hệ y = G s bị lệch {err_sys:.2e} -> kiểm lại dấu/liên hợp!"

    # Kiểm đầu vào 1 khối đơn (2, 64)
    z1_zf = sfbc_zf_decode(Y_1, H_1)
    z1_mmse = sfbc_mmse_decode(Y_1, H_1, noise_var=1e-12)
    assert z1_zf.shape == (N_FFT,) and z1_mmse.shape == (N_FFT,)
    assert np.max(np.abs(z1_zf - s_1)) < 1e-11
    assert np.max(np.abs(z1_mmse - s_1)) < 1e-9

    # (b) Nối nhiều khối qua giao diện main.py của rayleigh_awgn_channel (profile 'long', không nhiễu)
    n_blocks = 25
    bits = gen_bit(n_blocks * N_FFT * 4, rng=100)
    s = qam16_mod(bits).reshape(n_blocks, N_FFT)
    X = _sfbc_encode_batch(s)
    x = _ofdm_mod_batch(X, N_CP)

    d, p = get_profile("long")
    y, H = rayleigh_awgn_channel(x, snr_db=300.0, n_fft=N_FFT, n_taps=len(d),
                                 n_cp=N_CP, delays=d, powers=p, rng=42)
    Y = ofdm_demod(y, n_fft=N_FFT, n_cp=N_CP)

    z_zf = sfbc_zf_decode(Y, H)
    z_mmse = sfbc_mmse_decode(Y, H, noise_var=1e-12)
    assert np.max(np.abs(z_zf - s)) < 1e-8
    assert np.max(np.abs(z_mmse - s)) < 1e-8
    assert np.array_equal(qam16_demod(z_zf), bits), "ZF có lỗi trên kênh không nhiễu!"
    assert np.array_equal(qam16_demod(z_mmse), bits), "MMSE có lỗi trên kênh không nhiễu!"
    print(f"[OK] Test 3: Kênh chọn lọc mạnh không nhiễu -> y == G s (lệch {err_sys:.1e}), BER = SER = 0")


# ---------------- TEST 4: Kênh Rayleigh phẳng có nhiễu -> MMSE == ZF ----------------
def test_4_flat_mmse_equals_zf():
    n_blocks = 40
    bits = gen_bit(n_blocks * N_FFT * 4, rng=7)
    s = qam16_mod(bits).reshape(n_blocks, N_FFT)
    x = _ofdm_mod_batch(_sfbc_encode_batch(s), N_CP)

    ebn0_db = 5.0
    n0 = float(ebn0_to_n0(ebn0_db))
    snr_db = ebn0_db + 10.0 * np.log10(4.0)
    d, p = get_profile("flat")

    y, H = rayleigh_awgn_channel(x, snr_db=snr_db, n_fft=N_FFT, n_taps=1,
                                 n_cp=N_CP, delays=d, powers=p, rng=99)
    Y = ofdm_demod(y, n_fft=N_FFT, n_cp=N_CP)

    z_mmse = sfbc_mmse_decode(Y, H, noise_var=n0)
    z_zf = sfbc_zf_decode(Y, H)
    diff = np.max(np.abs(z_mmse - z_zf))
    assert diff < 1e-12, f"Kênh phẳng MMSE != ZF (lệch {diff:.2e}) -> sai bước chia gain g_i!"
    print(f"[OK] Test 4: Kênh phẳng có nhiễu 5 dB -> MMSE trùng khít ZF (lệch tối đa {diff:.2e})")


# ---------------- TEST 5: Đối chiếu nhanh BER/SER & cờ use_approx_H trên kênh 'long' ----------------
def test_5_sanity_ber_and_approx_H():
    n_blocks = 400
    ebn0_db = 5.0
    n0 = float(ebn0_to_n0(ebn0_db))
    snr_db = ebn0_db + 10.0 * np.log10(4.0)

    bits = gen_bit(n_blocks * N_FFT * 4, rng=2026)
    s = qam16_mod(bits).reshape(n_blocks, N_FFT)
    x = _ofdm_mod_batch(_sfbc_encode_batch(s), N_CP)

    # Kênh 'main' tại 5 dB (tham chiếu kế hoạch mục 6.2: BER ~ 0.0214, SER ~ 0.0811)
    d_m, p_m = get_profile("main")
    y_m, H_m = rayleigh_awgn_channel(x, snr_db=snr_db, n_fft=N_FFT, n_taps=4,
                                     n_cp=N_CP, delays=d_m, powers=p_m, rng=2026)
    Y_m = ofdm_demod(y_m, n_fft=N_FFT, n_cp=N_CP)
    z_m = sfbc_mmse_decode(Y_m, H_m, noise_var=n0)
    rx_bits_m = qam16_demod(z_m)

    wrong = (bits != rx_bits_m).reshape(n_blocks, N_FFT, 4)
    ber = wrong.mean()
    ser = wrong.any(axis=-1).mean()
    assert ser / 4.0 <= ber <= ser, "Vi phạm bất đẳng thức SER/4 <= BER <= SER!"
    assert 0.015 < ber < 0.030, f"BER tại 5 dB ({ber:.4f}) lệch bất thường so với tham chiếu ~0.0214"

    # Kênh 'long' tại 15 dB: dùng H[a] cho cả cặp phải kém hẳn dùng đúng H[a], H[b] (mục 6.3)
    d_l, p_l = get_profile("long")
    n0_15 = float(ebn0_to_n0(15.0))
    snr_15 = 15.0 + 10.0 * np.log10(4.0)
    y_l, H_l = rayleigh_awgn_channel(x, snr_db=snr_15, n_fft=N_FFT, n_taps=4,
                                     n_cp=N_CP, delays=d_l, powers=p_l, rng=2026)
    Y_l = ofdm_demod(y_l, n_fft=N_FFT, n_cp=N_CP)
    ber_exact = (bits != qam16_demod(sfbc_mmse_decode(Y_l, H_l, n0_15))).mean()
    ber_approx = (bits != qam16_demod(sfbc_mmse_decode(Y_l, H_l, n0_15, use_approx_H=True))).mean()
    assert ber_exact < 0.005 and ber_approx > 0.10, "Cờ use_approx_H không cho sai lệch kỳ vọng!"

    print(f"[OK] Test 5: Kênh 'main' 5 dB -> BER = {ber:.4f} (~0.0214), SER = {ser:.4f} (~0.0811)")
    print(f"             Kênh 'long' 15 dB -> dùng đúng H[a],H[b]: BER = {ber_exact:.5f} | "
          f"dùng chung H[a]: BER = {ber_approx:.4f}")


if __name__ == "__main__":
    test_1_qam16_gray()
    test_2_ofdm_rx()
    test_3_sign_conj_noiseless()
    test_4_flat_mmse_equals_zf()
    test_5_sanity_ber_and_approx_H()
    print("\nTất cả 5 test phần thu (rx/) đều đạt.")