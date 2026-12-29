import numpy as np

from rot_givens import rot_givens


def chol_soma(G, x):
    """Dado o fator de Cholesky G de A, devolve o de
    A + x x^T."""
    G = np.array(G, dtype=float)
    x = np.array(x, dtype=float)
    for k in range(len(x)):
        c, s = rot_givens(G[k, k], x[k])
        g = G[k:, k].copy()
        G[k:, k] = c * g + s * x[k:]  # rotação de colunas
        x[k:] = c * x[k:] - s * g     # de (G x)
    return G
