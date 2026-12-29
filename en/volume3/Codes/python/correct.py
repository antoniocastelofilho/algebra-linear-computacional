import numpy as np


def correct(A, x, r, W, Z):
    """Corrects x in the range of W, so that Z^T r = 0.
    Takes r = b - A x; returns the corrected x and r.
    """
    V = A @ W
    y = np.linalg.solve(Z.T @ V, Z.T @ r)
    return x + W @ y, r - V @ y
