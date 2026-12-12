import numpy as np
from rx import ofdm_demod


def ofdm_mod(X, n_cp=16):
    """IFFT đơn vị (norm='ortho') + chèn CP: X (2, n, N_FFT) -> x (2, n*(N_FFT+N_CP))."""
    X = np.asarray(X, dtype=complex)
    x = np.fft.ifft(X, axis=-1, norm="ortho")
    x_cp = np.concatenate([x[..., -n_cp:], x], axis=-1) if n_cp > 0 else x
    return x_cp.reshape(X.shape[0], -1)


__all__ = ["ofdm_mod", "ofdm_demod"]