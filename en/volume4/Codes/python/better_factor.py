import mumps
import scipy.sparse as sp
from sksparse import cholmod, umfpack


def better_factor(A, tol=1e-12):
    """Returns a function that solves A x = b. If A is
    symmetric, up to tol, uses Cholesky, from CHOLMOD, or
    L D L^T, from MUMPS. If it is not, uses LU, from
    UMFPACK.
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
