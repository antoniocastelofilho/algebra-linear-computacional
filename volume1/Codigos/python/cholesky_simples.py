import numpy as np


def cholesky_simples(A):
    """Fator de Cholesky G, com A = G G^T."""
    n = A.shape[0]
    G = np.zeros((n, n))
    for k in range(n):
        s = A[k, k] - G[k, :k] @ G[k, :k]
        if s <= 0:
            raise ValueError('A não é positivo-definida')
        G[k, k] = np.sqrt(s)
        G[k+1:, k] = (A[k+1:, k]
                      - G[k+1:, :k] @ G[k, :k]) / G[k, k]
    return G
