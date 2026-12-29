import numpy as np

from rot_givens import rot_givens


def chol_update(G, x):
    """Given the Cholesky factor G of A, returns that of A
    + x x^T."""
    G = np.array(G, dtype=float)
    x = np.array(x, dtype=float)
    for k in range(len(x)):
        c, s = rot_givens(G[k, k], x[k])
        g = G[k:, k].copy()
        G[k:, k] = c * g + s * x[k:]  # column rotation
        x[k:] = c * x[k:] - s * g     # of (G x)
    return G
