import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular


def pagerank_gs(P, alpha, tol, kmax):
    """PageRank by Gauss-Seidel on (I - alpha P) y = 1,
    where P has the columns of the links, with sum 1 or 0.
    Returns x = y / sum(y) and the number of sweeps.
    """
    n = P.shape[0]
    A = sp.csr_matrix(sp.identity(n) - alpha * P)
    M = sp.tril(A, format="csr")
    y = np.ones(n)
    for k in range(kmax):
        r = 1 - A @ y
        if np.abs(r).sum() <= tol * n:
            return y / y.sum(), k
        y = y + spsolve_triangular(M, r)
    return y / y.sum(), kmax
