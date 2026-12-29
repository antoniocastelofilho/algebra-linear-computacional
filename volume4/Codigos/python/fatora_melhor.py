import mumps
import scipy.sparse as sp
from sksparse import cholmod, umfpack


def fatora_melhor(A, tol=1e-12):
    """Devolve uma função que resolve A x = b. Se A é
    simétrica, a menos de tol, usa Cholesky, na CHOLMOD,
    ou L D L^T, no MUMPS. Se não é, usa LU, na UMFPACK.
    """
    A = sp.csc_array(A)
    if abs(A - A.T).max() > tol * abs(A).max():
        return umfpack.umf_factor(A).solve
    S = sp.csc_array((A + A.T) / 2)
    if (S.diagonal() > 0).all():
        try:
            return cholmod.cho_factor(S).solve
        except cholmod.CholmodNotPositiveDefiniteError:
            pass
    F = mumps.Context()
    F.set_matrix(S, symmetric=True)
    F.factor(ordering="metis")
    return F.solve
