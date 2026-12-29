import numpy as np
from gmres import gmres


def gmres_m(prod, b, x, m, tol, kmax):
    """GMRES(m): restarts every m steps, until the
    tolerance or kmax products. Returns x and the list of
    the residual norms.
    """
    target = tol * np.linalg.norm(b)
    norms = [np.linalg.norm(b - prod(x))]
    while norms[-1] > target and len(norms) <= kmax:
        x, new = gmres(prod, b, x, m, tol)
        norms[-1:] = new          # new[0] is ||b - A x||
    return x, norms
