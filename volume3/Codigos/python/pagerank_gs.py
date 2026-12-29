import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular


def pagerank_gs(P, alfa, tol, kmax):
    """PageRank por Gauss-Seidel em (I - alfa P) y = 1, em
    que P tem as colunas dos links, com soma 1 ou 0.
    Devolve x = y / sum(y) e o número de varreduras.
    """
    n = P.shape[0]
    A = sp.csr_matrix(sp.identity(n) - alfa * P)
    M = sp.tril(A, format="csr")
    y = np.ones(n)
    for k in range(kmax):
        r = 1 - A @ y
        if np.abs(r).sum() <= tol * n:
            return y / y.sum(), k
        y = y + spsolve_triangular(M, r)
    return y / y.sum(), kmax
