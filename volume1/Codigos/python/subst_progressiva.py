import numpy as np


def subst_progressiva(L, b):
    """Resolve L x = b, com L triangular inferior
    invertível. Por colunas: cada passo aplica uma matriz
    de Gauss a b."""
    x = np.array(b, dtype=float)
    n = len(x)
    for j in range(n):
        x[j] /= L[j, j]
        x[j+1:] -= x[j] * L[j+1:, j]
    return x
