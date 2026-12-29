import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from sksparse import cholmod


def fatora_esparsa(A):
    """Devolve uma função que resolve A x = b. Tenta
    Cholesky se A é simétrica com diagonal positiva; se
    não é, ou se a tentativa falha, usa P A Q = L U.
    """
    A = sp.csc_array(A)
    sim = abs(A - A.T).max() == 0
    if sim and (A.diagonal() > 0).all():
        try:
            return cholmod.cho_factor(A).solve
        except cholmod.CholmodNotPositiveDefiniteError:
            pass
    return ssl.splu(A).solve
