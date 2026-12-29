import numpy as np


def restaura_imagem(B, c, mu):
    """Restaura a imagem B = A X A^T + ruído, com A
    circulante de primeira coluna c, por Tikhonov com
    parâmetro mu >= 0."""
    d = np.fft.fft(c)
    lam = np.outer(d, d)     # autovalores do borramento
    Y = np.conj(lam) * np.fft.fft2(B)
    Y /= np.abs(lam)**2 + mu**2
    return np.fft.ifft2(Y).real
