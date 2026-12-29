import numpy as np

from resolve_plu import resolve_plu


def pagerank(L, alfa):
    """PageRank do grafo com l_{i,j} = 1 se j aponta para
    i. Resolve (I - alfa P) x = (1 - alfa)/n 1, com P
    estocástica por colunas."""
    n = L.shape[0]
    P = np.zeros((n, n))
    for j in range(n):
        s = np.sum(L[:, j])
        if s > 0:
            P[:, j] = L[:, j] / s    # segue um link de j
        else:
            P[:, j] = 1 / n          # sem links: salta
    A = np.eye(n) - alfa * P       # dominante por colunas
    b = (1 - alfa) / n * np.ones(n)
    return resolve_plu(A, b)
