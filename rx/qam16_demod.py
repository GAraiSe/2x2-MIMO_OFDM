# ==============================================================================
# qam16_demod.py — GIẢI ĐIỀU CHẾ CỨNG 16-QAM VUÔNG GÁN MÃ GRAY
# Quy ước khớp ngược 1-1 với tx/qam16_mod.py (Es = 1):
#   Mức mỗi trục I, Q : [-3, -1, +1, +3] / sqrt(10)
#   Nhãn Gray 2 bit   : [00, 01, 11, 10]
#   Thứ tự 4 bit      : [b0, b1, b2, b3] với (b0, b1) cho trục I và (b2, b3) cho trục Q.
#   Ngưỡng quyết định : {-2, 0, +2} sau khi nhân trục với sqrt(10).
# ==============================================================================

import numpy as np


def qam16_demod(s, return_symbols=False):
    """
    Giải điều chế cứng 16-QAM Gray theo hợp đồng giao diện main.py.

    Tham số:
        s              : mảng ký hiệu phức sau cân bằng (tự trải phẳng 1-D)
        return_symbols : mặc định False -> chỉ trả về bits (1-D) đúng yêu cầu main.py;
                         nếu True -> trả về (bits, s_hat) để lấy thêm ký hiệu quyết định cứng.

    Trả về:
        bits           : mảng 1-D dtype int8, độ dài 4 * s.size
        (bits, s_hat)  : nếu return_symbols=True
    """
    s = np.asarray(s, dtype=complex).reshape(-1)
    if s.size == 0:
        raise ValueError("Mảng ký hiệu đầu vào s không được rỗng")

    scale = np.sqrt(10.0)
    I_s = s.real * scale
    Q_s = s.imag * scale

    # b0, b2 quyết định dấu (>= 0 -> 1, < 0 -> 0)
    # b1, b3 quyết định biên độ trong/ngoài (|x| < 2 -> 1 ứng mức ±1, |x| >= 2 -> 0 ứng mức ±3)
    b0 = (I_s >= 0.0).astype(np.int8)
    b1 = (np.abs(I_s) < 2.0).astype(np.int8)
    b2 = (Q_s >= 0.0).astype(np.int8)
    b3 = (np.abs(Q_s) < 2.0).astype(np.int8)

    bits = np.stack([b0, b1, b2, b3], axis=-1).reshape(-1)
    if not return_symbols:
        return bits

    # Tái tạo ký hiệu cứng trên chòm sao chuẩn Es = 1: (2*b_sign - 1) * (3 - 2*b_mag) / sqrt(10)
    I_hat = (2 * b0.astype(float) - 1.0) * (3.0 - 2.0 * b1.astype(float))
    Q_hat = (2 * b2.astype(float) - 1.0) * (3.0 - 2.0 * b3.astype(float))
    s_hat = (I_hat + 1j * Q_hat) / scale
    return bits, s_hat