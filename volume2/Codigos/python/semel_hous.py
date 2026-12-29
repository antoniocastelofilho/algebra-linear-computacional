import numpy as np


def semel_hous(A, Q, v, i, c, l):
    """Semelhança H_v A H_v, com H_v atuando nos índices
    i. Altera, no lugar, as linhas i de A, da coluna c em
    diante, e as colunas i, nas l primeiras linhas.
    Acumula Q <- Q H_v."""
    if np.any(v):
        b = 2 / (v @ v)
        A[i, c:] -= b*np.outer(v, v @ A[i, c:])
        A[:l, i] -= b*np.outer(A[:l, i] @ v, v)
        Q[:, i] -= b*np.outer(Q[:, i] @ v, v)
