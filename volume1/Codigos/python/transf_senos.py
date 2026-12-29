import numpy as np


def transf_senos(X):
    """Devolve S_n X, com S_n a matriz da transformada de
    senos, por uma FFT de comprimento 2(n+1) aplicada a
    cada coluna."""
    n, q = X.shape
    z = np.zeros((1, q))
    W = np.vstack([z, X, z, -X[::-1, :]])
    W = np.fft.fft(W, axis=0)        # da extensão ímpar
    return -W[1:n+1, :].imag / np.sqrt(2 * (n + 1))
