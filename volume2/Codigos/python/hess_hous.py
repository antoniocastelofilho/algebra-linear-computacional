import numpy as np
from householder import householder
from semel_hous import semel_hous


def hess_hous(A):
    """H = Q^T A Q Hessenberg superior."""
    H = np.array(A, float)
    n = len(H)
    Q = np.eye(n)
    for k in range(n-2):
        i = slice(k+1, n)
        v, alfa = householder(H[i, k])
        semel_hous(H, Q, v, i, k, n)
        H[k+1, k] = alfa
        H[k+2:, k] = 0
    return H, Q
