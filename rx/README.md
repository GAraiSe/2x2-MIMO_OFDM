# `rx/` — Khối thu OFDM, Giải mã SFBC (MMSE/ZF) và 16-QAM Gray (Nguyễn Thành Vinh — Thành viên 4)

Khối **Thu** trong sơ đồ hệ thống 2×2 MIMO-OFDM (kế hoạch mục 2.1):

```
y (2 anten thu, 2 × n·80)
   ──► [Bỏ CP + FFT ortho] ──► Y (2, n, 64)
                                  ──► [Ghép cặp (2p, 2p+1) + MMSE / ZF + chia g_i] ──► z (n, 64)
                                           ▲
                                    H (2, 2, n, 64), N0
                                                                                          ──► [16-QAM Gray] ──► bits (n·256,)
```

`main.py` gọi khối thu thông qua 3 module cầu nối ở thư mục gốc (`ofdm.py`, `equalizer.py`, `modem.py`):

```python
from rx import ofdm_demod, sfbc_mmse_decode, sfbc_zf_decode, qam16_demod

Y    = ofdm_demod(y, n_fft=64, n_cp=16)       # (2, n*80) -> (2, n, 64)
z    = sfbc_mmse_decode(Y, H, noise_var=N0)   # (2, n, 64), (2, 2, n, 64) -> (n, 64)
z_zf = sfbc_zf_decode(Y, H)                   # (2, n, 64), (2, 2, n, 64) -> (n, 64)
bits = qam16_demod(z.reshape(-1))             # (n*64,) -> (n*256,)
```

---

## 1. Cấu trúc thư mục

| File | Hàm chính | Vai trò |
|---|---|---|
| `ofdm_rx.py` | `ofdm_demod`, `ofdm_rx` | Cắt khung thành `n` khối, bỏ `N_CP = 16` mẫu đầu, tính FFT đơn vị (`norm="ortho"`) |
| `sfbc_decode.py` | `build_pair_system`, `sfbc_mmse_decode`, `sfbc_zf_decode` | Ghép 32 cặp sóng mang `(2p, 2p+1)`, cân bằng MMSE (có hiệu chỉnh `g_i`) và bộ thu ZF |
| `qam16_demod.py` | `qam16_demod` | Quyết định cứng độc lập trên trục I/Q và tách 4 bit Gray (`Es = 1`) |
| `__init__.py` | — | Xuất các hàm chính để bên ngoài gọi `from rx import ...` |
| `test_rx.py` | 5 test | Kiểm chứng vòng kín với `tx/` và `channel/` |
| `README.md` | — | Tài liệu mô tả thiết kế, giao diện và kiểm thử khối thu |

Luồng dữ liệu nội bộ: `ofdm_demod` → `build_pair_system` → `sfbc_mmse_decode` / `sfbc_zf_decode` → `qam16_demod`.

---

## 2. Giải điều chế OFDM (`ofdm_rx.py`)

- **Bỏ tiền tố vòng (CP):** cắt bỏ `N_CP = 16` mẫu đầu của mỗi khối `80` mẫu (`N_FFT + N_CP`) để loại bỏ hoàn toàn phần chồng lấn ISI từ đuôi tích chập khối trước (khi `N_CP >= d_max`).
- **FFT đơn vị (`norm="ortho"`):** biến tích chập tuyến tính với kênh đa đường thành 64 sóng mang phẳng song song `Y_i[k] = H_i1[k]·X_1[k] + H_i2[k]·X_2[k] + N_i[k]`.
- **Bảo toàn năng lượng nhiễu:** theo định lý Parseval, FFT `ortho` giữ nguyên phương sai nhiễu phức `E|N_i[k]|² = N0` ở cả miền thời gian và miền tần số (tương thích với `H` tính bằng FFT thông thường từ `channel/`).
- Đặt bí danh `ofdm_rx = ofdm_demod` để đồng bộ cả tên trong bản kế hoạch và `main.py`.

---

## 3. Ghép cặp sóng mang và cân bằng SFBC (`sfbc_decode.py`)

### 3.1. Hệ phương trình cặp sóng mang `(a = 2p, b = 2p + 1)`

Từ ma trận phát Alamouti `X_SFBC = (1/√2) · [[s1, -s2*], [s2, s1*]]`, lấy liên hợp phức tại sóng mang lẻ `b` để tuyến tính hóa hệ theo `s = [s1, s2]^T`:

```
y = [ Y1[a], Y2[a], Y1*[b], Y2*[b] ]^T  =  G · [s1, s2]^T  +  n

G = (1/√2) · [[ H11[a],   H12[a]  ],
              [ H21[a],   H22[a]  ],
              [ H12*[b], -H11*[b] ],
              [ H22*[b], -H21*[b] ]]
```

**Lưu ý dấu và liên hợp:**
- Hai hàng dưới lấy liên hợp `Y_i*[b]` và dùng đúng đáp ứng kênh tại sóng mang `b` (`H[b]`).
- Ở hàng 3–4 của `G`, cột 1 (ứng với `s1`) là `+H_i2*[b]`, cột 2 (ứng với `s2`) là `-H_i1*[b]`.
- Hệ số `1/√2` nằm sẵn trong `G`, giữ nguyên quy ước `E[|s|²] = Es = 1` và `E[n·n^H] = N0·I_4`.

### 3.2. Bộ thu MMSE (có hiệu chỉnh hệ số khuếch đại)

1. Lập ma trận hệ số `A = G^H G + (N0 / Es) · I_2`.
2. Giải hệ tuyến tính `A · s_tilde = G^H · y` (dùng `np.linalg.solve` thay cho nghịch đảo tường minh; có dự phòng `pinv` nếu kênh fading sâu suy biến).
3. **Hiệu chỉnh gain (`g_i = Re([W·G]_ii)`):** giải `A · (W·G) = G^H G`, lấy đường chéo `g_i` và chia `z_i = s_tilde_i / g_i`. Bước này khử hiện tượng ước lượng MMSE co chòm sao về gốc tọa độ — đặc biệt quan trọng với 16-QAM vì có ngưỡng quyết định biên độ `±2/√10`.
4. Ghép trả đúng vị trí sóng mang chẵn/lẻ: `z[:, 0::2] = z1`, `z[:, 1::2] = z2`.

### 3.3. Bộ thu ZF và cờ đối chứng `use_approx_H`

- **ZF (`sfbc_zf_decode`):** giải bình phương tối thiểu `(G^H G) · z = G^H · y` không điều chuẩn (`W_ZF · G = I_2` nên `g_i = 1`).
- **Kênh phẳng (`H[a] = H[b]`):** `G^H G = c·I_2`, khi đó MMSE sau chia `g_i` **trùng khít ZF trên từng mẫu** và đạt bậc phân tập lý thuyết 4.
- **Cờ `use_approx_H=True`:** thay `H[b]` bằng `H[a]` trong `build_pair_system` để phục vụ thí nghiệm đo sàn lỗi do xấp xỉ kênh trên profile trễ lớn `long` (`[0, 5, 10, 15]`, mục 6.3 kế hoạch).
- Hỗ trợ cả đầu vào theo lô (`Y: (2, n, 64)`, `H: (2, 2, n, 64)`) lẫn 1 khối đơn (`Y: (2, 64)`, `H: (2, 2, 64)`).

---

## 4. Giải điều chế cứng 16-QAM Gray (`qam16_demod.py`)

Khớp ngược 1–1 với `tx/qam16_mod.py` (`LUT = [-3, -1, +3, +1] / √10`, 2 bit đầu cho trục I, 2 bit sau cho trục Q). Nhân hai trục với `√10`, quyết định độc lập theo 3 ngưỡng `{-2, 0, +2}`:

| Khoảng giá trị `x` (sau nhân `√10`) | Mức quyết định cứng | 2 bit Gray (`b_dấu`, `b_độ_lớn`) |
|---|---|---|
| `x < -2` | `-3 / √10` | `00` |
| `-2 <= x < 0` | `-1 / √10` | `01` |
| `0 <= x < +2` | `+1 / √10` | `11` |
| `x >= +2` | `+3 / √10` | `10` |

Quy tắc rút gọn cho cả I (`b0, b1`) và Q (`b2, b3`):
- Bit dấu: `1` nếu `x >= 0`, ngược lại `0`.
- Bit độ lớn: `1` nếu `|x| < 2` (vòng trong `±1`), `0` nếu `|x| >= 2` (vòng ngoài `±3`).

Mặc định `qam16_demod(s)` trả về mảng 1-D `bits` (`dtype=int8`) theo đúng hợp đồng `main.py`; truyền `return_symbols=True` nếu cần lấy thêm ký hiệu quyết định cứng `(bits, s_hat)`.

---

## 5. Hợp đồng giao diện & Module cầu nối cho `main.py`

| Hàm trong `main.py` | Nguồn thực thi | Đầu vào | Đầu ra |
|---|---|---|---|
| `ofdm.ofdm_demod` | `rx/ofdm_rx.py` | `y: (2, n·80)`, `n_fft=64`, `n_cp=16` | `Y: (2, n, 64)` |
| `equalizer.sfbc_mmse_decode` | `rx/sfbc_decode.py` | `Y: (2, n, 64)`, `H: (2, 2, n, 64)`, `noise_var` | `z: (n, 64)` |
| `equalizer.sfbc_zf_decode` | `rx/sfbc_decode.py` | `Y: (2, n, 64)`, `H: (2, 2, n, 64)` | `z: (n, 64)` |
| `modem.qam16_demod` | `rx/qam16_demod.py` | `s: (n·64,)` | `bits: (n·256,)` |

---

## 6. Kiểm thử

Chạy kiểm thử độc lập khối thu (nối trực tiếp `tx/` và `channel/`):

```bash
python rx/test_rx.py
```

| # | Test | Nội dung kiểm chứng | Tiêu chí đạt |
|---|---|---|---|
| 1 | `test_1_qam16_gray` | Vòng kín đủ 16 điểm với `tx/qam16_mod`, `Es = 1`, 3 ngưỡng I/Q | 0 bit sai, sai số ký hiệu `< 1e-12` |
| 2 | `test_2_ofdm_rx` | Shape `(2, n, 64)`, khôi phục `X`, bảo toàn `N0` qua FFT `ortho` | Lệch `< 1e-12`, `đo/N0 ≈ 1,00` |
| 3 | `test_3_sign_conj_noiseless` | Kiểm trực tiếp `y == G·s` và dấu/liên hợp trên kênh `long` không nhiễu | Lệch hệ `< 1e-12`, `BER = SER = 0` |
| 4 | `test_4_flat_mmse_equals_zf` | Kênh phẳng `flat` tại 5 dB kiểm bước hiệu chỉnh gain `g_i` | `max|z_mmse - z_zf| < 1e-12` |
| 5 | `test_5_sanity_ber_and_approx_H` | Kiểm nhanh kênh `main` (5 dB) và cờ `use_approx_H=True` trên `long` (15 dB) | `SER/4 <= BER <= SER`, tái hiện sàn lỗi khi xấp xỉ `H[a]` |

Chạy kiểm thử tích hợp toàn hệ thống với `main.py`:

```bash
python main.py --selftest
python main.py --selftest --profile flat
python main.py --selftest --profile long
```

---

## 7. Giả thiết & giới hạn

- Biết chính xác đáp ứng tần số kênh `H[i, j, n, k]` (CSI hoàn hảo, chưa có khối ước lượng kênh pilot LS/LMMSE).
- Đồng bộ thời gian và tần số lý tưởng (không xét sai lệch tần số sóng mang CFO gây ICI).
- Bộ tách 16-QAM sử dụng quyết định cứng (chưa xuất LLR mềm để ghép với mã sửa lỗi kênh).