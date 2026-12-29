import numpy as np
from rot_givens import rot_givens


def swap_schur(T, Q, k):
    """Swaps T[k,k] and T[k+1,k+1] of T upper triangular.
    Returns T and Q."""
    T, Q = T.copy(), Q.copy()
    a, b = T[k, k], T[k+1, k+1]
    if a != b:
        c, s = rot_givens(T[k, k+1], b - a)
        G = np.array([[c, s], [-s, c]])
        i = slice(k, k+2)
        T[i, k:] = G @ T[i, k:]
        T[:k+2, i] = T[:k+2, i] @ G.T
        Q[:, i] = Q[:, i] @ G.T
        T[k+1, k] = 0
    return T, Q
