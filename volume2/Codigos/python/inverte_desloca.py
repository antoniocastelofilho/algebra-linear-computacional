import numpy as np
from lanczos_reinicio import lanczos_reinicio
from scipy.sparse import csc_array
from scipy.sparse.linalg import splu, spsolve_triangular


def inverte_desloca(A, G, tau, p, m):
    """p autovalores de A x = lam B x mais próximos de
    tau, com A simétrica e B = G G^T, G triangular
    inferior, esparsas."""
    lu = splu(csc_array(A - tau*(G @ G.T)))
    f = lambda y: G.T @ lu.solve(G @ y)
    b = np.ones(A.shape[0])
    mu, Y, nprod = lanczos_reinicio(f, b, p, m, 1e-12)
    X = spsolve_triangular(G.T.tocsr(), Y, lower=False)
    return tau + 1/mu, X, nprod
