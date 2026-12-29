import numpy as np


def count_smaller(a, b, tau):
    """Number of eigenvalues smaller than tau of the
    tridiagonal matrix with diagonal a and subdiagonal
    b."""
    b2 = np.concatenate(([0.0], np.square(b)))
    tiny = np.finfo(float).tiny*max(1, b2.max())
    m, d = 0, 1.0
    for ai, bi in zip(a, b2):
        d = ai - tau - bi/d
        if abs(d) < tiny:
            d = -tiny
        if d < 0:
            m += 1
    return m
