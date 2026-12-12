# ==============================================================================
# ofdm_rx.py — KHỐI THU OFDM: BỎ TIỀN TỐ VÒNG (CP) VÀ BIẾN ĐỔI FFT ĐƠN VỊ
# Lý thuyết:
#   - Bỏ N_CP mẫu đầu của mỗi khối OFDM để loại bỏ phần bị nhiễu ISI từ khối trước.
#   - Dùng FFT đơn vị (norm="ortho", tức chia sqrt(N_FFT)) để bảo toàn năng lượng
#     (định lý Parseval) -> phương sai nhiễu AWGN sau FFT vẫn đúng bằng N0.
# ==============================================================================

import numpy as np


def ofdm_demod(rx_time, n_fft=64, n_cp=16):
    """
    Khối thu OFDM theo đúng hợp đồng giao diện main.py:
        ofdm_demod(y, n_fft=64, n_cp=16) -> Y

    Tham số:
        rx_time : mảng phức shape (..., n * (n_fft + n_cp)), vd (2, n * 80)
        n_fft   : kích thước FFT (mặc định 64)
        n_cp    : độ dài tiền tố vòng CP (mặc định 16)

    Trả về:
        Y       : lưới tần số shape (..., n, n_fft), vd (2, n, 64)
    """
    rx_time = np.asarray(rx_time, dtype=complex)
    if n_fft <= 0 or n_cp < 0:
        raise ValueError("n_fft phải > 0 và n_cp phải >= 0")

    blk = n_fft + n_cp
    if rx_time.ndim < 1 or rx_time.shape[-1] == 0 or rx_time.shape[-1] % blk != 0:
        raise ValueError(
            f"Trục cuối của rx_time ({rx_time.shape}) phải là bội dương của N_FFT + N_CP = {blk}"
        )

    n_blocks = rx_time.shape[-1] // blk
    # Cắt chuỗi liên tiếp thành từng khối OFDM độ dài (N_FFT + N_CP)
    rx_blocks = rx_time.reshape(*rx_time.shape[:-1], n_blocks, blk)
    # Bỏ N_CP mẫu đầu tiên (CP)
    rx_no_cp = rx_blocks[..., n_cp : n_cp + n_fft]
    # Biến đổi FFT đơn vị theo trục sóng mang
    return np.fft.fft(rx_no_cp, n=n_fft, axis=-1, norm="ortho")


# Bí danh trùng tên hàm trong bảng phân công kế hoạch
ofdm_rx = ofdm_demod