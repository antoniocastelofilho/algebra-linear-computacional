import numpy as np

from forward_subst import forward_subst
from back_subst import back_subst
from ldlt_bk import ldlt_bk


def solve_ldlt(A, b):
    """Solves A x = b, with A symmetric, by PAP^T = L D
    L^T."""
    L, D, p = ldlt_bk(A)
    n = len(b)
    y = forward_subst(L, b[p])   # L y = P b
    k = 0
    while k < n:                     # D z = y, by blocks
        s = 2 if k < n - 1 and D[k+1, k] != 0 else 1
        K = slice(k, k + s)
        y[K] = np.linalg.solve(D[K, K], y[K])
        k += s
    x = np.zeros(n)
    x[p] = back_subst(L.T, y) # L^T w = z, x = P^T w
    return x
