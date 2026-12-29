import numpy as np


def simple_cholesky(A):
    """Cholesky factor G, with A = G G^T."""
    n = A.shape[0]
    G = np.zeros((n, n))
    for k in range(n):
        s = A[k, k] - G[k, :k] @ G[k, :k]
        if s <= 0:
            raise ValueError('A is not positive definite')
        G[k, k] = np.sqrt(s)
        G[k+1:, k] = (A[k+1:, k]
                      - G[k+1:, :k] @ G[k, :k]) / G[k, k]
    return G
