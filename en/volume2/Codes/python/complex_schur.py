import numpy as np
from rot_c import rot_c


def complex_schur(T, Q):
    """From the real to the complex Schur form: one
    rotation for each block of order 2."""
    T, Q = T.astype(complex), Q.astype(complex)
    for k in range(len(T)-1):
        if T[k+1, k] != 0:
            i = slice(k, k+2)
            mu = np.linalg.eigvals(T[i, i])[0]
            G = rot_c(mu - T[k+1, k+1], T[k+1, k])
            T[i, k:] = G @ T[i, k:]
            T[:k+2, i] = T[:k+2, i] @ G.conj().T
            Q[:, i] = Q[:, i] @ G.conj().T
            T[k+1, k] = 0
    return T, Q
