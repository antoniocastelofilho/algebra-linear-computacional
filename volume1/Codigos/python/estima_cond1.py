import numpy as np

from subst_progressiva import subst_progressiva
from subst_regressiva import subst_regressiva


def estima_cond1(A, L, U, p):
    """Estima kappa_1(A) a partir de PA = LU, sem formar a
    inversa (método de Hager, com o teste de Higham)."""
    n = A.shape[0]
    x = np.ones(n) / n
    g = 0
    for _ in range(5):                   # A y = x
        y = subst_progressiva(L, x[p])
        y = subst_regressiva(U, y)
        g = max(g, np.linalg.norm(y, 1))
        xi = np.where(y >= 0, 1.0, -1.0)
        z = np.zeros(n)                  # A^T z = xi
        y = subst_progressiva(U.T, xi)
        z[p] = subst_regressiva(L.T, y)
        j = np.argmax(np.abs(z))
        if abs(z[j]) <= z @ x:
            break
        x = np.zeros(n)                  # x = e_j
        x[j] = 1
    t = np.arange(n)                     # teste de Higham
    w = (-1.0) ** t * (1 + t / max(n - 1, 1))
    y = subst_regressiva(U, subst_progressiva(L, w[p]))
    g = max(g, 2 * np.linalg.norm(y, 1) / (3 * n))
    return np.linalg.norm(A, 1) * g
