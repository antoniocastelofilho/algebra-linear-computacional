import numpy as np


def rot_c(x, y):
    """Complex unitary matrix G of order 2 that takes (x,
    y) to (r, 0), r >= 0."""
    r = np.hypot(abs(x), abs(y))
    if r == 0:
        return np.eye(2)
    return np.array([[np.conj(x), np.conj(y)], [-y, x]])/r
