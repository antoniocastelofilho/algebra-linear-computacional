import numpy as np


def inc_chol(A):
    """Incomplete Cholesky: G lower triangular, with zeros
    where A has zeros, and G G^T close to A.
    """
    G = np.tril(np.array(A, dtype=float))
    S = G != 0                       # allowed positions
    for k in range(len(A)):
        G[k, k] = np.sqrt(G[k, k])
        G[k+1:, k] /= G[k, k]
        for j in np.flatnonzero(S[k+1:, k]) + k + 1:
            u = G[j:, k] * G[j, k]
            G[j:, j] -= u * S[j:, j]   # drops the rest
    return G
