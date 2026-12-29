import scipy.sparse as sp
from scipy.sparse.linalg import splu


def schur_lsc(F, B, d):
    """Approximation of S^{-1}, with S = B F^{-1} B', by
    the commutator. The vector d is the diagonal of the
    mass matrix of the velocity. Returns the function r ->
    S^{-1} r.
    """
    T = sp.diags(1 / d)
    W = B @ T @ F @ T @ B.T
    L = splu(sp.csc_matrix(B @ T @ B.T))
    return lambda r: L.solve(W @ L.solve(r))
