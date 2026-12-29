import numpy as np
from householder import householder


def bidiag_hous(A):
    """Upper bidiagonal U^T A V, with diagonal d and
    superdiagonal f; A is m x n, m >= n."""
    A = np.array(A, float)
    m, n = A.shape
    U, V = np.eye(m), np.eye(n)
    for k in range(n):
        v, alpha = householder(A[k:, k])
        if np.any(v):                # H_v A
            b = 2 / (v @ v)
            A[k:, k:] -= b*np.outer(v, v @ A[k:, k:])
            U[:, k:] -= b*np.outer(U[:, k:] @ v, v)
            A[k, k] = alpha
        if k == n-1:
            break
        j = slice(k+1, n)
        v, alpha = householder(A[k, j])
        if np.any(v):                # A H_v
            b = 2 / (v @ v)
            A[k:, j] -= b*np.outer(A[k:, j] @ v, v)
            V[:, j] -= b*np.outer(V[:, j] @ v, v)
            A[k, k+1] = alpha
    d, f = np.diag(A).copy(), np.diag(A[:n], 1).copy()
    return d, f, U, V
