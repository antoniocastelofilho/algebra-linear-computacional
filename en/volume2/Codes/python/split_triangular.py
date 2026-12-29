import numpy as np
from sim_addition import sim_addition


def split_triangular(T):
    """Upper triangular T and B = S^{-1} T S, with the
    same diagonal, and B[i,k] = 0 whenever T[i,i] !=
    T[k,k]."""
    B = np.array(T, float)
    n = len(B)
    S = np.eye(n)
    for k in range(1, n):
        for i in range(k-1, -1, -1):
            if B[i, i] != B[k, k]:
                beta = B[i, k] / (B[i, i] - B[k, k])
                sim_addition(B, S, beta, i, k)
                B[i, k] = 0
    return B, S
