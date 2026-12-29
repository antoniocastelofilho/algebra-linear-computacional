import scipy.sparse as sp
from scipy.sparse.linalg import splu


def schur_lsc(F, B, d):
    """Aproximação de S^{-1}, com S = B F^{-1} B', pelo
    comutador. O vetor d é a diagonal da matriz de massa
    da velocidade. Devolve a função r -> S^{-1} r.
    """
    T = sp.diags(1 / d)
    W = B @ T @ F @ T @ B.T
    L = splu(sp.csc_matrix(B @ T @ B.T))
    return lambda r: L.solve(W @ L.solve(r))
