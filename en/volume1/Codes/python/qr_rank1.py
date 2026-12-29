import numpy as np

from rot_givens import rot_givens


def qr_rank1(Q, R, u, v):
    """Given A = QR (Q m x m), u, and v, returns Q and R
    such that A + u v^T = QR, with two Givens sweeps."""
    Q = np.array(Q, dtype=float)
    R = np.array(R, dtype=float)
    m, n = R.shape
    w = Q.T @ u
    for k in range(m - 2, -1, -1):       # w -> rho e_1
        K = slice(k, k + 2)              # R -> Hessenberg
        c, s = rot_givens(w[k], w[k+1])
        G = np.array([[c, s], [-s, c]])
        w[K] = G @ w[K]
        R[K, k:] = G @ R[K, k:]
        Q[:, K] = Q[:, K] @ G.T
    R[0, :] += w[0] * v
    for k in range(min(n, m - 1)):       # R -> triangular
        K = slice(k, k + 2)
        c, s = rot_givens(R[k, k], R[k+1, k])
        G = np.array([[c, s], [-s, c]])
        R[K, k:] = G @ R[K, k:]
        R[k+1, k] = 0
        Q[:, K] = Q[:, K] @ G.T
    return Q, R
