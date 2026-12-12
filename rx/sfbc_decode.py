# ==============================================================================
# sfbc_decode.py — GHÉP QUAN SÁT TỪNG CẶP, GIẢI MÃ SFBC-MMSE VÀ BỘ THU ZF
# Lý thuyết (kế hoạch mục 2.3 – 2.4):
#   Bên phát mã hóa cặp sóng mang (a=2p, b=2p+1):
#       X_SFBC = (1/sqrt(2)) * [[s1, -s2*],
#                               [s2,  s1*]]
#   Tại bên thu, lấy liên hợp hàng sóng mang b để đưa về hệ tuyến tính y = G s + n:
#       y = [Y1[a], Y2[a], Y1*[b], Y2*[b]]^T
#       G = (1/sqrt(2)) * [[H11[a],   H12[a] ],
#                          [H21[a],   H22[a] ],
#                          [H12*[b], -H11*[b]],
#                          [H22*[b], -H21*[b]]]
#   MMSE phải chia hệ số khuếch đại g_i = Re([W G]_ii) để không làm co chòm sao 16-QAM.
# ==============================================================================

import numpy as np


def _normalize_inputs(Y, H):
    """Chuẩn hóa đầu vào về dạng theo lô: Y (2, n, K) và H (2, 2, n, K)."""
    Y = np.asarray(Y, dtype=complex)
    H = np.asarray(H, dtype=complex)

    if Y.ndim == 2 and H.ndim == 3:
        single_block = True
        Y = Y[:, None, :]
        H = H[:, :, None, :]
    elif Y.ndim == 3 and H.ndim == 4:
        single_block = False
    else:
        raise ValueError(
            f"Y phải có shape (2, n, K) hoặc (2, K), H phải có shape (2, 2, n, K) hoặc (2, 2, K). "
            f"Nhận được Y={Y.shape}, H={H.shape}"
        )

    if Y.shape[0] != 2 or H.shape[:2] != (2, 2):
        raise ValueError(f"SFBC 2x2 yêu cầu Nr=Nt=2, nhận Y={Y.shape}, H={H.shape}")
    if H.shape[2:] != Y.shape[1:]:
        raise ValueError(f"Trục (n, K) của H {H.shape[2:]} không khớp với Y {Y.shape[1:]}")
    if Y.shape[-1] % 2 != 0:
        raise ValueError(f"Số sóng mang N_FFT={Y.shape[-1]} phải chẵn để ghép cặp (2p, 2p+1)")

    return Y, H, single_block


def build_pair_system(Y, H, use_approx_H=False):
    """
    Ghép quan sát từng cặp sóng mang (a=2p, b=2p+1).

    Tham số:
        Y            : (2, n, K)      [rx, block, k]
        H            : (2, 2, n, K)   [rx, tx, block, k]
        use_approx_H : nếu True, dùng H[a] thay cho H[b] (phục vụ kịch bản đối chứng mục 6.3)

    Trả về:
        y : (n, K/2, 4)
        G : (n, K/2, 4, 2)
    """
    Ya, Yb = Y[:, :, 0::2], Y[:, :, 1::2]
    Ha = H[..., 0::2]
    Hb = Ha if use_approx_H else H[..., 1::2]

    # Vector quan sát: 2 hàng đầu tại a, 2 hàng sau lấy liên hợp tại b
    y = np.stack([Ya[0], Ya[1], np.conj(Yb[0]), np.conj(Yb[1])], axis=-1)

    # Ma trận kênh tương đương G: chú ý đảo cột và dấu trừ ở hàng 3-4
    G = np.empty(Ya.shape[1:] + (4, 2), dtype=complex)
    G[..., 0, 0] = Ha[0, 0]
    G[..., 0, 1] = Ha[0, 1]
    G[..., 1, 0] = Ha[1, 0]
    G[..., 1, 1] = Ha[1, 1]
    G[..., 2, 0] = np.conj(Hb[0, 1])
    G[..., 2, 1] = -np.conj(Hb[0, 0])
    G[..., 3, 0] = np.conj(Hb[1, 1])
    G[..., 3, 1] = -np.conj(Hb[1, 0])

    return y, G / np.sqrt(2.0)


def _unpack_pairs(z_pairs):
    """Đưa mảng cặp ký hiệu (n, K/2, 2) về đúng thứ tự sóng mang (n, K)."""
    n_blocks, n_pairs, _ = z_pairs.shape
    z = np.empty((n_blocks, 2 * n_pairs), dtype=complex)
    z[:, 0::2] = z_pairs[..., 0]
    z[:, 1::2] = z_pairs[..., 1]
    return z


def sfbc_mmse_decode(Y, H, noise_var, es=1.0, use_approx_H=False):
    """
    Giải mã SFBC-MMSE có hiệu chỉnh hệ số khuếch đại g_i = Re([W G]_ii):
        A       = G^H G + (N0 / Es) I_2
        s_tilde = A^{-1} G^H y
        W G     = A^{-1} (G^H G)
        z_i     = s_tilde_i / g_i

    Tham số:
        Y         : (2, n, K) hoặc (2, K)
        H         : (2, 2, n, K) hoặc (2, 2, K)
        noise_var : phương sai nhiễu N0 tại mỗi anten thu
        es        : năng lượng ký hiệu trung bình (mặc định 1.0)

    Trả về:
        z         : (n, K) hoặc (K,) — ký hiệu sau cân bằng đưa vào qam16_demod
    """
    if noise_var < 0:
        raise ValueError("noise_var (N0) phải >= 0")
    if es <= 0:
        raise ValueError("es phải > 0")

    Y, H, single_block = _normalize_inputs(Y, H)
    y, G = build_pair_system(Y, H, use_approx_H=use_approx_H)

    GH = np.conj(np.swapaxes(G, -1, -2))                      # (n, K/2, 2, 4)
    GHG = GH @ G                                              # (n, K/2, 2, 2)
    A = GHG + (float(noise_var) / float(es)) * np.eye(2, dtype=complex)

    # Giải hệ tuyến tính thay cho nghịch đảo tường minh để ổn định số học
    try:
        s_tilde = np.linalg.solve(A, GH @ y[..., None])[..., 0]
        WG = np.linalg.solve(A, GHG)
    except np.linalg.LinAlgError:
        A_inv = np.linalg.pinv(A)
        s_tilde = (A_inv @ (GH @ y[..., None]))[..., 0]
        WG = A_inv @ GHG

    # Hiệu chỉnh gain g_i = Re([W G]_ii) cho quyết định biên độ 16-QAM
    g = np.real(np.diagonal(WG, axis1=-2, axis2=-1))          # (n, K/2, 2)
    z = _unpack_pairs(s_tilde / g)

    return z[0] if single_block else z


def sfbc_zf_decode(Y, H, use_approx_H=False):
    """
    Bộ thu SFBC-ZF (bình phương tối thiểu không điều chuẩn):
        z = (G^H G)^{-1} G^H y

    Tham số:
        Y : (2, n, K) hoặc (2, K)
        H : (2, 2, n, K) hoặc (2, 2, K)

    Trả về:
        z : (n, K) hoặc (K,)
    """
    Y, H, single_block = _normalize_inputs(Y, H)
    y, G = build_pair_system(Y, H, use_approx_H=use_approx_H)

    GH = np.conj(np.swapaxes(G, -1, -2))                      # (n, K/2, 2, 4)
    GHG = GH @ G                                              # (n, K/2, 2, 2)

    try:
        z_pairs = np.linalg.solve(GHG, GH @ y[..., None])[..., 0]
    except np.linalg.LinAlgError:
        z_pairs = (np.linalg.pinv(G) @ y[..., None])[..., 0]

    z = _unpack_pairs(z_pairs)
    return z[0] if single_block else z