import numpy as np
from householder import householder


def bidiag_hous(A):
    """U^T A V bidiagonal superior, com diagonal d e
    sobrediagonal f; A é m x n, m >= n."""
    A = np.array(A, float)
    m, n = A.shape
    U, V = np.eye(m), np.eye(n)
    for k in range(n):
        v, alfa = householder(A[k:, k])
        if np.any(v):                # H_v A
            b = 2 / (v @ v)
            A[k:, k:] -= b*np.outer(v, v @ A[k:, k:])
            U[:, k:] -= b*np.outer(U[:, k:] @ v, v)
            A[k, k] = alfa
        if k == n-1:
            break
        j = slice(k+1, n)
        v, alfa = householder(A[k, j])
        if np.any(v):                # A H_v
            b = 2 / (v @ v)
            A[k:, j] -= b*np.outer(A[k:, j] @ v, v)
            V[:, j] -= b*np.outer(V[:, j] @ v, v)
            A[k, k+1] = alfa
    d, f = np.diag(A).copy(), np.diag(A[:n], 1).copy()
    return d, f, U, V
