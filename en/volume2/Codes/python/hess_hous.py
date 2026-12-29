import numpy as np
from householder import householder
from sim_hous import sim_hous


def hess_hous(A):
    """Upper Hessenberg H = Q^T A Q."""
    H = np.array(A, float)
    n = len(H)
    Q = np.eye(n)
    for k in range(n-2):
        i = slice(k+1, n)
        v, alpha = householder(H[i, k])
        sim_hous(H, Q, v, i, k, n)
        H[k+1, k] = alpha
        H[k+2:, k] = 0
    return H, Q
