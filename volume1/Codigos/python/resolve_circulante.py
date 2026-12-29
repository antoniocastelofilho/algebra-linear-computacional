import numpy as np


def resolve_circulante(c, b):
    """Resolve A x = b, com A circulante de primeira
    coluna c."""
    x = np.fft.ifft(np.fft.fft(b) / np.fft.fft(c))
    if np.isrealobj(c) and np.isrealobj(b):
        x = x.real
    return x
