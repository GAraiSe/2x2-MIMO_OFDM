import numpy as np


def sfbc_encode(s):
    """Mã hóa SFBC Alamouti hỗ trợ cả 1-D (K,) và lô 2-D (n, K) theo chuẩn main.py."""
    s = np.asarray(s, dtype=complex)
    if s.shape[-1] % 2 != 0:
        raise ValueError("Số sóng mang N_FFT phải chẵn để ghép cặp (2p, 2p+1)")
    s1 = s[..., 0::2]
    s2 = s[..., 1::2]
    X = np.empty((2,) + s.shape, dtype=complex)
    X[0, ..., 0::2] = s1
    X[0, ..., 1::2] = -np.conj(s2)
    X[1, ..., 0::2] = s2
    X[1, ..., 1::2] = np.conj(s1)
    return X / np.sqrt(2.0)


__all__ = ["sfbc_encode"]
