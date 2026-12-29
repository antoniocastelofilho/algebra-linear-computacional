import numpy as np


def fft_recursiva(x):
    """Transformada discreta de Fourier de x, com n
    potência de 2."""
    n = len(x)
    if n == 1:
        return np.array(x, dtype=complex)
    p = fft_recursiva(x[0::2])           # x_1, x_3, ...
    q = fft_recursiva(x[1::2])           # x_2, x_4, ...
    d = np.exp(-2j * np.pi * np.arange(n // 2) / n)
    return np.concatenate([p + d * q, p - d * q])
