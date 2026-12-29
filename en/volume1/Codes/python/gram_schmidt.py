import numpy as np


def gram_schmidt(A, modified):
    """Classical (modified = False) or modified (modified
    = True) Gram-Schmidt."""
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for k in range(n):
        v = np.array(A[:, k], dtype=float)
        for j in range(k):
            if modified:
                R[j, k] = Q[:, j] @ v        # updated
            else:
                R[j, k] = Q[:, j] @ A[:, k]  # original
            v -= R[j, k] * Q[:, j]
        R[k, k] = np.linalg.norm(v)
        Q[:, k] = v / R[k, k]
    return Q, R
