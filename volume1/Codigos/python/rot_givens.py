import numpy as np


def rot_givens(xi, xj):
    """Devolve c e s da rotação que leva (xi, xj) a
    (r, 0), com r >= 0."""
    if xj == 0:
        c = -1.0 if xi < 0 else 1.0     # garante r >= 0
        return c, 0.0
    r = np.hypot(xi, xj)   # evita overflow em xi^2 + xj^2
    return xi / r, xj / r
