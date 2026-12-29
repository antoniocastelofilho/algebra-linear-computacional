import numpy as np
from householder import householder


def tridiag_hous(A):
    """Tridiagonal Q^T A Q, with diagonal a and
    subdiagonal b."""
    A = np.array(A, float)
    n = len(A)
    Q = np.eye(n)
    for k in range(n-2):
        i = slice(k+1, n)
        v, alpha = householder(A[i, k])
        if np.any(v):
            beta = 2 / (v @ v)
            p = beta*(A[i, i] @ v)
            w = p - (beta/2)*(p @ v)*v
            A[i, i] -= np.outer(v, w) + np.outer(w, v)
            Q[:, i] -= beta*np.outer(Q[:, i] @ v, v)
            A[k+1, k] = alpha
    return np.diag(A).copy(), np.diag(A, -1).copy(), Q
