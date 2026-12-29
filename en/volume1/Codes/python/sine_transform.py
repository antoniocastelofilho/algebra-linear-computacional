import numpy as np


def sine_transform(X):
    """Returns S_n X, with S_n the matrix of the sine
    transform, by an FFT of length 2(n+1) applied to each
    column."""
    n, q = X.shape
    z = np.zeros((1, q))
    W = np.vstack([z, X, z, -X[::-1, :]])
    W = np.fft.fft(W, axis=0)        # of odd extension
    return -W[1:n+1, :].imag / np.sqrt(2 * (n + 1))
