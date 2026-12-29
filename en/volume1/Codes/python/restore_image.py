import numpy as np


def restore_image(B, c, mu):
    """Restores the image B = A X A^T + noise, with A
    circulant with first column c, by Tikhonov with
    parameter mu >= 0."""
    d = np.fft.fft(c)
    lam = np.outer(d, d)     # eigenvalues of the blurring
    Y = np.conj(lam) * np.fft.fft2(B)
    Y /= np.abs(lam)**2 + mu**2
    return np.fft.ifft2(Y).real
