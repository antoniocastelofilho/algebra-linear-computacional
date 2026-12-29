import numpy as np


def bidiag_lanczos(A, v, k):
    """k steps: A V[:, :k] = U B, with B upper bidiagonal,
    with diagonal d and superdiagonal f[:-1]."""
    m, n = A.shape
    U, V = np.zeros((m, k)), np.zeros((n, k+1))
    d, f = np.zeros(k), np.zeros(k)
    V[:, 0] = v / np.linalg.norm(v)
    for j in range(k):
        u = A @ V[:, j]
        u = u - U[:, :j] @ (U[:, :j].T @ u)
        d[j] = np.linalg.norm(u)
        U[:, j] = u / d[j]
        w = A.T @ U[:, j]
        w = w - V[:, :j+1] @ (V[:, :j+1].T @ w)
        f[j] = np.linalg.norm(w)
        V[:, j+1] = w / f[j]
    return d, f, U, V
