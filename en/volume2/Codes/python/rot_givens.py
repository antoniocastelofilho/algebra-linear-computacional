import numpy as np


def rot_givens(xi, xj):
    """Returns c and s of the rotation that takes (xi, xj)
    to (r, 0), with r >= 0."""
    if xj == 0:
        c = -1.0 if xi < 0 else 1.0     # ensures r >= 0
        return c, 0.0
    r = np.hypot(xi, xj)   # no overflow in xi^2 + xj^2
    return xi / r, xj / r
