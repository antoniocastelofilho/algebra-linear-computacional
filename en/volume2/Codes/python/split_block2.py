import numpy as np
from rot_givens import rot_givens


def split_block2(T, Q, k):
    """Makes the block of T with indices k and k+1
    triangular, if its eigenvalues are real. Returns T and
    Q."""
    T, Q = T.copy(), Q.copy()
    i = slice(k, k+2)
    (a, b), (c, d) = T[i, i]
    h = (a - d)/2
    delta = h*h + b*c
    if delta >= 0:
        root = np.sqrt(delta)
        r = h + root if h >= 0 else h - root
        cs, sn = rot_givens(r, c)
        G = np.array([[cs, sn], [-sn, cs]])
        T[i, k:] = G @ T[i, k:]
        T[:k+2, i] = T[:k+2, i] @ G.T
        Q[:, i] = Q[:, i] @ G.T
        T[k+1, k] = 0
    return T, Q
