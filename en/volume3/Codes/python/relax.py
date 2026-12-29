import numpy as np


def relax(A, x, r, order):
    """Relaxation: zeros one coordinate of r at a time, in
    the given order. Takes r = b - A x; returns x and r.
    """
    x = np.array(x, dtype=float)
    r = np.array(r, dtype=float)
    for i in order:
        t = r[i] / A[i, i]
        x[i] += t
        r -= t * A[:, i]       # (I - m_i e_i^T) r
        r[i] = 0
    return x, r
