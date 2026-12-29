import numpy as np


def recursive_fft(x):
    """Discrete Fourier transform of x, with n a power of
    2."""
    n = len(x)
    if n == 1:
        return np.array(x, dtype=complex)
    p = recursive_fft(x[0::2])           # x_1, x_3, ...
    q = recursive_fft(x[1::2])           # x_2, x_4, ...
    d = np.exp(-2j * np.pi * np.arange(n // 2) / n)
    return np.concatenate([p + d * q, p - d * q])
