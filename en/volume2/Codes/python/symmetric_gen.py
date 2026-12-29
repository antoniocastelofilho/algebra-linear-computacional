import numpy as np
from tridiag_hous import tridiag_hous
from tridiag_qr import tridiag_qr
from scipy.linalg import solve_triangular


def symmetric_gen(A, B):
    """A X = B X diag(lam), with A symmetric, B positive
    definite, and X^T B X = I; lam in increasing order."""
    G = np.linalg.cholesky(B)
    M = solve_triangular(G, A, lower=True)
    C = solve_triangular(G, M.T, lower=True)
    a, b, Q = tridiag_hous((C + C.T)/2)
    lam, Q, _ = tridiag_qr(a, b, Q)
    i = np.argsort(lam)
    return lam[i], solve_triangular(G.T, Q[:, i])
