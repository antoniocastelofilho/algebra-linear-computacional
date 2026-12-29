import numpy as np

from householder import householder


def qr_householder(A):
    """Decomposition A = QR by Householder reflections."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    Q = np.eye(m)
    for k in range(min(n, m - 1)):
        v, alpha = householder(R[k:, k])
        if np.linalg.norm(v) > 0:
            beta = 2 / (v @ v)
            R[k:, :] -= beta * np.outer(v, v @ R[k:, :])
            Q[:, k:] -= beta * np.outer(Q[:, k:] @ v, v)
    return Q, R
