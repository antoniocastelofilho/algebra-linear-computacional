import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from sksparse import cholmod


def sparse_factor(A):
    """Returns a function that solves A x = b. Tries
    Cholesky if A is symmetric with positive diagonal; if
    it is not, or if the attempt fails, uses P A Q = L U.
    """
    A = sp.csc_array(A)
    sym = abs(A - A.T).max() == 0
    if sym and (A.diagonal() > 0).all():
        try:
            return cholmod.cho_factor(A).solve
        except cholmod.CholmodNotPositiveDefiniteError:
            pass
    return ssl.splu(A).solve
