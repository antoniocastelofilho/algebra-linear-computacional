import numpy as np


def back_subst(U, b):
    """Solves U x = b, with U invertible upper triangular,
    by columns."""
    x = np.array(b, dtype=float)
    n = len(x)
    for j in range(n - 1, -1, -1):   # n-1, ..., 1, 0
        x[j] /= U[j, j]
        x[:j] -= x[j] * U[:j, j]
    return x
