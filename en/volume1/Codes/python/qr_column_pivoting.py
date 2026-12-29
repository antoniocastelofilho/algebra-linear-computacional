import numpy as np

from householder import householder


def qr_column_pivoting(A):
    """QR decomposition with column pivoting: at each
    step, the column of largest norm moves to position k.
    Returns Q, R, and p, with A[:, p] = Q R."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    Q = np.eye(m)
    p = np.arange(n)
    for k in range(min(m, n)):
        j = k + np.argmax(np.sum(R[k:, k:]**2, axis=0))
        R[:, [k, j]] = R[:, [j, k]]          # R T_{k,j}
        p[[k, j]] = p[[j, k]]
        v, alpha = householder(R[k:, k])
        if k < m - 1 and np.linalg.norm(v) > 0:
            beta = 2 / (v @ v)
            R[k:, :] -= beta * np.outer(v, v @ R[k:, :])
            Q[:, k:] -= beta * np.outer(Q[:, k:] @ v, v)
    return Q, R, p
