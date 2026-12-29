import numpy as np
from sem_soma import sem_soma


def separa_triangular(T):
    """T e B = S^{-1} T S triangulares superiores, com a
    mesma diagonal, e B[i,k] = 0 sempre que T[i,i] !=
    T[k,k]."""
    B = np.array(T, float)
    n = len(B)
    S = np.eye(n)
    for k in range(1, n):
        for i in range(k-1, -1, -1):
            if B[i, i] != B[k, k]:
                beta = B[i, k] / (B[i, i] - B[k, k])
                sem_soma(B, S, beta, i, k)
                B[i, k] = 0
    return B, S
