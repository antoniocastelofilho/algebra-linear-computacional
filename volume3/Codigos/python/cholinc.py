import numpy as np


def cholinc(A):
    """Cholesky incompleta: G triangular inferior, com
    zeros onde A tem zeros, e G G^T próxima de A.
    """
    G = np.tril(np.array(A, dtype=float))
    S = G != 0                       # posições permitidas
    for k in range(len(A)):
        G[k, k] = np.sqrt(G[k, k])
        G[k+1:, k] /= G[k, k]
        for j in np.flatnonzero(S[k+1:, k]) + k + 1:
            u = G[j:, k] * G[j, k]
            G[j:, j] -= u * S[j:, j]   # descarta o resto
    return G
