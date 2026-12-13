# Mô phỏng hệ thống 2×2 MIMO-OFDM bằng MATLAB (Đề tài 8)

**Bài tập lớn Thông tin số (Kỳ 20261) — Đề tài số 8**  
Phiên bản **MATLAB thuần** (không cần Communications Toolbox, chạy trên mọi bản MATLAB R2016b+ và MATLAB Online) mô phỏng hệ thống **2×2 MIMO-OFDM**, điều chế **16-QAM mã Gray**, mã hóa **SFBC Alamouti**, kênh **Rayleigh đa đường + AWGN**, cân bằng **MMSE & ZF**, kèm đối chứng **1×1 SISO-OFDM** và **đủ 4 nhóm đồ thị** theo kế hoạch.

---

## 1. Kiến trúc thư mục

```text
2x2-MIMO_OFDM/  (branch prj_matlab)
├── config.m                     # Thành viên 1: Cấu hình dùng chung, profile kênh, quy đổi Eb/N0 -> N0
├── main.m                       # Thành viên 1: Điểm vào chính (selftest + sweep + SISO + chòm sao + xuất file)
├── run_selftest.m               # Thành viên 1: Kiểm thử tích hợp toàn chuỗi (kiểm chứng từng module)
├── theoretical_16qam_awgn.m     # Thành viên 1/5: Công thức chính xác BER/SER 16-QAM Gray trên AWGN
├── simulate_siso_rayleigh.m     # Thành viên 5: Mô phỏng đối chứng 1×1 SISO-OFDM trên cùng kênh Rayleigh
├── plot_all_results.m           # Thành viên 5: Xuất 4 nhóm đồ thị 300 dpi (BER/SER, MIMO vs SISO, MMSE vs ZF, Chòm sao)
├── tx/                          # Thành viên 2: Phía phát (Tx)
│   ├── gen_bit.m                #   Sinh chuỗi bit nhị phân
│   ├── qam16_mod.m              #   Ánh xạ 16-QAM Gray chuẩn hóa Es = 1
│   ├── sfbc_encode.m            #   Mã hóa SFBC Alamouti (hỗ trợ 1 khối và lô nhiều khối)
│   ├── ofdm_mod.m               #   IFFT trực giao sqrt(N)*ifft + chèn CP
│   └── test_tx.m                #   Unit test phía phát
├── channel/                     # Thành viên 3: Kênh truyền (Channel)
│   ├── get_channel_profile.m    #   3 profile kênh: main, flat, long & tương quan tần số |R(dk)|
│   ├── rayleigh_mimo_channel.m  #   Sinh tap Rayleigh đa đường 2×2 (hoặc 1×1) & đáp ứng tần số H
│   ├── apply_channel_time.m     #   Tích chập tuyến tính miền thời gian
│   ├── add_awgn.m               #   Sinh & cộng nhiễu trắng Gauss phức CN(0, N0)
│   ├── rayleigh_awgn_channel.m  #   Khối kênh đầy đủ (block fading + overlap-add ISI + AWGN)
│   └── test_channel.m           #   Unit test kênh truyền
└── rx/                          # Thành viên 4: Phía thu & Cân bằng (Rx)
    ├── ofdm_demod.m             #   Bỏ CP + FFT trực giao fft/sqrt(N)
    ├── sfbc_mmse_decode.m       #   Giải mã SFBC-MMSE vector hóa (có hiệu chỉnh gain g_i, hỗ trợ use_approx_H)
    ├── sfbc_zf_decode.m         #   Giải mã SFBC-ZF vector hóa
    ├── qam16_demod.m            #   Giải điều chế cứng 16-QAM Gray
    └── test_rx.m                #   Unit test phía thu (vòng kín với tx/ và channel/)
```

---

## 2. Quy ước toán học & chuẩn hóa

- **16-QAM Gray**: 2 bit đầu $\rightarrow$ trục $I$, 2 bit sau $\rightarrow$ trục $Q$; `00, 01, 11, 10` $\leftrightarrow$ `{-3, -1, +1, +3}` nhân $\frac{1}{\sqrt{10}}$ sao cho $E_s = 1$.
- **SFBC Alamouti**: $\mathbf{X}_{\text{SFBC}} = \frac{1}{\sqrt{2}}\begin{bmatrix} s_1 & -s_2^* \\ s_2 & s_1^* \end{bmatrix}$ trên từng cặp sóng mang kề $(2p-1, 2p)$ (tổng công suất 2 anten $= 1$).
- **OFDM trực giao (`ortho`)**: dùng `sqrt(N_FFT) * ifft(X, N_FFT, 1)` ở phát và `fft(y, N_FFT, 1) / sqrt(N_FFT)` ở thu để bảo toàn công suất tín hiệu và phương sai nhiễu $N_0$ (định lý Parseval).
- **Kênh Rayleigh**: $H_{ij}[k]$ là DFT thông thường (không chia $\sqrt{N_{\text{FFT}}}$), $\mathbb{E}[|H_{ij}[k]|^2] = 1$, mô phỏng tích chập thật miền thời gian kèm overlap-add giữa các khối OFDM.
- **Cân bằng MMSE**: giải hệ $4\times 2$ trên từng cặp sóng mang và chia hệ số khuếch đại $g_i = \text{Re}([\mathbf{W}\mathbf{G}]_{ii})$ để không làm co chòm sao 16-QAM.

---

## 3. Cách chạy trên MATLAB (Desktop hoặc MATLAB Online)

Mở MATLAB, đặt **Current Folder** tại thư mục gốc dự án (nơi chứa `main.m`), rồi chạy một trong các lệnh sau trong **Command Window**:

### 3.1. Chạy kiểm thử tích hợp & unit test

```matlab
% Kiểm thử tích hợp toàn hệ thống (profile 'main')
main('selftest')

% Kiểm thử thêm với profile 'flat' và 'long'
run_selftest(config('flat'))
run_selftest(config('long'))

% Chạy riêng từng module test
addpath('tx', 'channel', 'rx');
test_tx
test_channel
test_rx
```

### 3.2. Chạy thử nhanh (kiểm tra đủ 4 đồ thị trong vài giây)

```matlab
main('quick')
```

### 3.3. Chạy mô phỏng đầy đủ (lấy số liệu cho báo cáo & slide)

```matlab
% Kênh chính ('main': 4 tap [0, 1, 2, 3])
main

% Kênh phẳng đối chứng ('flat': 1 tap [0], MMSE == ZF)
main('profile', 'flat')

% Kênh chọn lọc tần số mạnh ('long': 4 tap [0, 5, 10, 15])
main('profile', 'long')

% Chạy không bật cửa sổ đồ thị (chỉ lưu file ảnh 300 dpi + CSV + JSON + MAT)
main('profile', 'main', 'show', false)
```

---

## 4. Kết quả xuất ra trong `results/`

Sau mỗi lần chạy `main`, toàn bộ dữ liệu và 4 nhóm đồ thị độ phân giải **300 dpi** được lưu tự động:

1. **`fig1_ber_ser_<profile>.png`**: Đường cong **BER & SER** của $2\times 2$ MIMO-OFDM (SFBC-MMSE) + đường lý thuyết SISO 16-QAM AWGN.
2. **`fig2_mimo_vs_siso_<profile>.png`**: So sánh độ lợi phân tập **$2\times 2$ MIMO-OFDM (SFBC-MMSE)** vs **$1\times 1$ SISO-OFDM (Rayleigh)** tại $\text{BER} = 10^{-3}$.
3. **`fig3_mmse_vs_zf_<profile>.png`**: So sánh bộ cân bằng **SFBC-MMSE** vs **SFBC-ZF** trên cả BER và SER.
4. **`fig4_constellation_<profile>.png`**: Biểu đồ **chòm sao 16-QAM** trước và sau cân bằng MMSE tại $E_b/N_0 = 5\text{ dB}$ và $20\text{ dB}$.
5. **`ber_ser_<profile>.csv`**, **`config_used_<profile>.json`**, **`results_<profile>.mat`**: Bảng số liệu, bản chụp cấu hình và dữ liệu gốc MATLAB để vẽ lại hoặc phân tích thêm.
