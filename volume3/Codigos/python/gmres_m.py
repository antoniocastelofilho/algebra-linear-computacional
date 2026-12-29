import numpy as np
from gmres import gmres


def gmres_m(prod, b, x, m, tol, kmax):
    """GMRES(m): recomeça a cada m passos, até a
    tolerância ou kmax produtos. Devolve x e a lista das
    normas dos resíduos.
    """
    alvo = tol * np.linalg.norm(b)
    normas = [np.linalg.norm(b - prod(x))]
    while normas[-1] > alvo and len(normas) <= kmax:
        x, novas = gmres(prod, b, x, m, tol)
        normas[-1:] = novas       # novas[0] é ||b - A x||
    return x, normas
