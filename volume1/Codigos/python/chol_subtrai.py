import numpy as np

from rot_givens import rot_givens
from subst_progressiva import subst_progressiva


def chol_subtrai(G, x):
    """Dado o fator de Cholesky G de A, devolve o de
    A - x x^T, que deve ser positivo-definida."""
    G = np.array(G, dtype=float)
    p = subst_progressiva(G, x)
    n, t = len(p), np.linalg.norm(p)
    if t >= 1:
        raise ValueError('não é positivo-definida')
    r = np.sqrt((1 - t) * (1 + t))
    z = np.zeros(n)
    for k in range(n - 1, -1, -1):
        c, s = rot_givens(r, p[k])
        r = np.hypot(r, p[k])
        g = G[k:, k].copy()
        G[k:, k] = c * g - s * z[k:]  # rotação de colunas
        z[k:] = c * z[k:] + s * g     # de (G z)
    return G                             # ao final, z = x
