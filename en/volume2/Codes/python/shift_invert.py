import numpy as np
from restarted_lanczos import restarted_lanczos
from scipy.sparse import csc_array
from scipy.sparse.linalg import splu, spsolve_triangular


def shift_invert(A, G, tau, p, m):
    """p eigenvalues of A x = lam B x closest to tau, with
    A symmetric and B = G G^T, G lower triangular, both
    sparse."""
    lu = splu(csc_array(A - tau*(G @ G.T)))
    f = lambda y: G.T @ lu.solve(G @ y)
    b = np.ones(A.shape[0])
    mu, Y, nprod = restarted_lanczos(f, b, p, m, 1e-12)
    X = spsolve_triangular(G.T.tocsr(), Y, lower=False)
    return tau + 1/mu, X, nprod
