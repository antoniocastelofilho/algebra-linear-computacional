import numpy as np


def subst_regressiva(U, b):
    """Resolve U x = b, com U triangular superior
    invertível, por colunas."""
    x = np.array(b, dtype=float)
    n = len(x)
    for j in range(n - 1, -1, -1):   # n-1, ..., 1, 0
        x[j] /= U[j, j]
        x[:j] -= x[j] * U[:j, j]
    return x
