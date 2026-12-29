import numpy as np

from subst_progressiva import subst_progressiva
from subst_regressiva import subst_regressiva
from ldlt_bk import ldlt_bk


def resolve_ldlt(A, b):
    """Resolve A x = b, com A simétrica, por
    PAP^T = L D L^T."""
    L, D, p = ldlt_bk(A)
    n = len(b)
    y = subst_progressiva(L, b[p])   # L y = P b
    k = 0
    while k < n:                     # D z = y, por blocos
        s = 2 if k < n - 1 and D[k+1, k] != 0 else 1
        K = slice(k, k + s)
        y[K] = np.linalg.solve(D[K, K], y[K])
        k += s
    x = np.zeros(n)
    x[p] = subst_regressiva(L.T, y) # L^T w = z, x = P^T w
    return x
