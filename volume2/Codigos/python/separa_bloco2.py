import numpy as np
from rot_givens import rot_givens


def separa_bloco2(T, Q, k):
    """Torna triangular o bloco dos índices k e k+1 de T,
    se os seus autovalores são reais. Devolve T e Q."""
    T, Q = T.copy(), Q.copy()
    i = slice(k, k+2)
    (a, b), (c, d) = T[i, i]
    h = (a - d)/2
    delta = h*h + b*c
    if delta >= 0:
        raiz = np.sqrt(delta)
        r = h + raiz if h >= 0 else h - raiz
        cs, sn = rot_givens(r, c)
        G = np.array([[cs, sn], [-sn, cs]])
        T[i, k:] = G @ T[i, k:]
        T[:k+2, i] = T[:k+2, i] @ G.T
        Q[:, i] = Q[:, i] @ G.T
        T[k+1, k] = 0
    return T, Q
