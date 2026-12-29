import numpy as np
from numba import njit


@njit
def subst_compilada(U, b):
    """Resolve U x = b, com U triangular superior, com os
    laços compilados pela Numba.
    """
    n = len(b)
    x = b.astype(np.float64)         # copia, sem inteiros
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            x[i] -= U[i, j] * x[j]
        x[i] /= U[i, i]
    return x
