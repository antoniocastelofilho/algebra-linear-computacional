import numpy as np
from tridiag_hous import tridiag_hous
from qr_tridiag import qr_tridiag
from scipy.linalg import solve_triangular


def simetrico_gen(A, B):
    """A X = B X diag(lam), com A simétrica, B positivo-
    definida e X^T B X = I; lam em ordem crescente."""
    G = np.linalg.cholesky(B)
    M = solve_triangular(G, A, lower=True)
    C = solve_triangular(G, M.T, lower=True)
    a, b, Q = tridiag_hous((C + C.T)/2)
    lam, Q, _ = qr_tridiag(a, b, Q)
    i = np.argsort(lam)
    return lam[i], solve_triangular(G.T, Q[:, i])
