import numpy as np


def solve_circulant(c, b):
    """Solves A x = b, with A circulant with first column
    c."""
    x = np.fft.ifft(np.fft.fft(b) / np.fft.fft(c))
    if np.isrealobj(c) and np.isrealobj(b):
        x = x.real
    return x
