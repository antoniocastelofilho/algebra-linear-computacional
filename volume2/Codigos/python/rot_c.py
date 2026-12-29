import numpy as np


def rot_c(x, y):
    """Matriz unitária G de ordem 2, complexa, que leva
    (x, y) a (r, 0), r >= 0."""
    r = np.hypot(abs(x), abs(y))
    if r == 0:
        return np.eye(2)
    return np.array([[np.conj(x), np.conj(y)], [-y, x]])/r
