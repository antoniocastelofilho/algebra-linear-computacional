import numpy as np
from numba import njit


@njit
def compiled_subst(U, b):
    """Solves U x = b, with U upper triangular, with the
    loops compiled by Numba.
    """
    n = len(b)
    x = b.astype(np.float64)         # copies, no integers
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            x[i] -= U[i, j] * x[j]
        x[i] /= U[i, i]
    return x
