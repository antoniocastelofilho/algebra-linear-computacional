import numpy as np


def forward_subst(L, b):
    """Solves L x = b, with L invertible lower triangular.
    By columns: each step applies a Gauss transformation
    to b."""
    x = np.array(b, dtype=float)
    n = len(x)
    for j in range(n):
        x[j] /= L[j, j]
        x[j+1:] -= x[j] * L[j+1:, j]
    return x
