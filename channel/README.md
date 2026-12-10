# `channel/` — Kênh Rayleigh đa đường 2×2 + AWGN (Thành viên 3)

Khối **Kênh** trong sơ đồ hệ thống (kế hoạch mục 2.1):

```
x (2 anten phát, đã IFFT + CP) ──► [4 liên kết Rayleigh đa đường h_ij] ──► (+) AWGN ──► y (2 anten thu)
                                              │
                                              └──► H[i, j, k] (CSI hoàn hảo, đưa cho bộ thu MMSE)
```

`main.py` chỉ gọi **một hàm**:

```python
from channel import rayleigh_awgn_channel
y, H = rayleigh_awgn_channel(x, snr_db, n_fft, n_taps, n_cp=..., delays=..., powers=...)
#  x : (2, n*(N_FFT+N_CP))   ->   y : (2, n*(N_FFT+N_CP)),   H : (2, 2, n, N_FFT)
```

---

## 1. Cấu trúc thư mục

| File | Hàm | Vai trò |
|---|---|---|
| `channel_profiles.py` | `PROFILES`, `get_profile`, `adjacent_corr` | 3 profile công suất trễ (PDP), tương quan tần số lý thuyết |
| `rayleigh_mimo_channel.py` | `rayleigh_mimo_channel`, `freq_response` | Sinh hệ số tap Rayleigh cho 4 liên kết, đổi sang đáp ứng tần số `H[k]` |
| `awgn.py` | `ebn0_to_n0`, `awgn` | Quy đổi Eb/N0 → N0, sinh nhiễu Gauss phức |
| `apply_channel.py` | `channel_freq`, `channel_time` | Cho tín hiệu qua kênh: nhân miền tần số / tích chập miền thời gian |
| `rayleigh_awgn_channel.py` | `rayleigh_awgn_channel` | **Hàm main.py gọi**: ghép các phần trên thành khối kênh hoàn chỉnh |
| `__init__.py` | — | Biến thư mục thành package để `from channel import ...` |
| `test_flow.py` | 7 test | Kiểm chứng các tính chất lý thuyết |

Luồng gọi bên trong: `rayleigh_awgn_channel` → `rayleigh_mimo_channel` (→ `get_profile`, `freq_response`) → `channel_time` → `awgn`.

---

## 2. Profile kênh (`channel_profiles.py`)

| Tên | Độ trễ (mẫu) | Công suất tap | Tương quan 2 sóng mang kề | Ý nghĩa |
|---|---|---|---|---|
| `main` | 0, 1, 2, 3 | 1/4 mỗi tap | 0,994 | Kênh chính của đề |
| `flat` | 0 | 1 | 1,000 | Đối chứng: fading phẳng, MMSE ≡ ZF |
| `long` | 0, 5, 10, 15 | 1/4 mỗi tap | 0,855 | Chọn lọc tần số mạnh, thử độ bền SFBC |

- Tổng công suất tap = 1 ⇒ **E|H[k]|² = 1**: kênh không khuếch đại hay suy hao trung bình.
- Tương quan tần số: **|R(Δk)| = |Σ P_l · e^(−j2π·Δk·d_l/N)|** (biến đổi Fourier của PDP). SFBC cần H[2p] ≈ H[2p+1], tức R(1) càng gần 1 càng tốt.

## 3. Sinh kênh Rayleigh (`rayleigh_mimo_channel.py`)

- **h_ij[l] ~ CN(0, P_l)**: sinh `(u + jv)/√2 · √P_l` với u, v ~ N(0,1).
  Gauss phức ⇒ biên độ |h| phân bố **Rayleigh** f(r) = 2r·e^(−r²), pha đều.
- Độc lập giữa **tap, 4 liên kết và các khối OFDM** ⇒ phân tập bậc N_t × N_r = 4.
- **Block fading**: kênh cố định trong 1 khối OFDM (kể cả CP), đổi độc lập giữa các khối.
- Đáp ứng tần số: **H[k] = Σ_l h[l] · e^(−j2πk·d_l/N)** — DFT *thường* (không chia √N),
  vì với IFFT/FFT `ortho` ta có đúng Y[k] = H[k]·X[k] + N[k].

## 4. Nhiễu AWGN (`awgn.py`)

- **N0 = Es / (4·γ_b) = 1 / (4·10^(Eb/N0/10))**, vì 16-QAM mang 4 bit/ký hiệu và Es = 1.
  Es/N0 = Eb/N0 + 6,02 dB. Eb "hữu ích": không tính năng lượng CP (+0,97 dB nếu tính).
- Nhiễu **n = √(N0/2)·(u + jv)** ⇒ E|n|² = N0, mỗi trục I/Q mang N0/2, độc lập giữa 2 anten thu.
- FFT `ortho` bảo toàn năng lượng (Parseval) ⇒ nhiễu sau FFT vẫn có phương sai N0.

| Eb/N0 (dB) | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|
| Es/N0 (dB) | 6,02 | 11,02 | 16,02 | 21,02 | 26,02 | 31,02 |
| N0 | 0,25 | 7,91e-2 | 2,5e-2 | 7,91e-3 | 2,5e-3 | 7,91e-4 |

## 5. Cho tín hiệu qua kênh (`apply_channel.py`)

| Hàm | Công thức | Dùng khi |
|---|---|---|
| `channel_freq(X, H, n0)` | Y[r,k] = Σ_t H[r,t,k]·X[t,k] + N[r,k] | Mô hình rút gọn sau FFT (nhanh) |
| `channel_time(x, h, delays, n0)` | y[r,n] = Σ_t Σ_l h[r,t,l]·x[t, n−d_l] + w[r,n] | Tích chập thật (đúng vật lý) |

Hai cách **trùng nhau chính xác khi N_CP ≥ trễ lớn nhất**: CP biến tích chập tuyến tính thành tích chập vòng,
và DFT của tích chập vòng = tích từng điểm.

## 6. Hàm cho `main.py` (`rayleigh_awgn_channel.py`)

1. Cắt `x` thành `n` khối dài N_FFT + N_CP = 80 mẫu.
2. Sinh `n` hiện thực kênh độc lập (mỗi khối 1 kênh).
3. Tích chập từng khối với kênh của khối đó, **giữ đuôi d_max mẫu và cộng chồng sang đầu khối sau** (overlap-add)
   ⇒ mô phỏng đúng ISI: khi N_CP ≥ d_max, phần chồng lấn nằm gọn trong CP và bị bỏ ở máy thu.
4. Cộng AWGN với **N0 = 10^(−SNR/10)**, SNR = Es/N0 (dB) do `main.py` truyền vào.
5. Trả về `y (2, n·80)` và `H (2, 2, n, 64)` đúng thứ tự trục `main.py` yêu cầu.

Không truyền `rng` thì hàm lấy seed từ `np.random` toàn cục — `main.py` đã gọi `np.random.seed` nên kết quả **tái lập được**.

---

## 7. Kiểm thử (`cd channel && python3 test_flow.py`)

| # | Test | Kết quả đo | Lý thuyết |
|---|---|---|---|
| 1 | Profile: tổng công suất, tương quan kề | 0,994 / 0,855 / 1 | công thức R(1) |
| 2 | Thống kê kênh | E\|H\| = 0,886; P(\|H\|² < 0,1) = 0,095; 4 liên kết độc lập | √π/2 = 0,886; 1 − e^(−0,1) = 0,095 |
| 3 | Tương quan tần số đo từ dữ liệu | khớp lý thuyết (sai < 0,01) | R(1) |
| 4 | AWGN | phương sai = N0 ở cả hai miền, I/Q chia đều | Parseval |
| 5 | Miền thời gian vs miền tần số | CP = 16: lệch ~1e-14; CP ngắn: NMSE −23 / −12 dB | tích chập vòng; ISI khi CP ngắn |
| 6 | Nối với `tx/` (TV2) | y = G·s đúng trên 32 cặp sóng mang | hệ SFBC tương đương (mục 2.3) |
| 7 | Giao diện `main.py` | shape đúng, Y = H·X, ISI khi CP ngắn, N0 đúng, tái lập theo seed | — |

**Selftest của `main.py`** (phần kênh, cả 3 profile): phương sai nhiễu = N0, E|H_ij|² = 1 trên 4 liên kết,
mỗi khối có kênh độc lập, tích chập thời gian + FFT == H·X (lệch ~1e-14) — **tất cả đạt**.

## 8. Kết quả toàn hệ thống dùng module này (`python3 main.py`)

| Kênh | Eb/N0 tại BER = 10⁻³ (MMSE) | Kế hoạch (mục 6) |
|---|---|---|
| `main` | 10,54 dB | 10,65 dB |
| `long` | 11,50 dB | BER 15 dB: 1,13e-4 (kế hoạch 1,09e-4) |
| `flat` | 10,31 dB (MMSE ≡ ZF) | MMSE ≡ ZF |

## 9. Giả thiết & giới hạn

- CSI hoàn hảo tại máy thu (không ước lượng kênh), đồng bộ thời gian/tần số lý tưởng.
- Block fading: kênh không đổi trong 1 khối OFDM — không mô phỏng Doppler trong khối.
- Độ trễ tap là số nguyên mẫu; các tap và liên kết không tương quan (anten đặt đủ xa).
