import numpy as np
from householder import householder


def deflacao_hous(A, x):
    """H_v A H_v = [lam w^T; 0 B], com A x = lam x.
    Devolve B, w e v; v recupera os autovetores de A."""
    v, _ = householder(x)
    b = 2 / (v @ v)
    A = A - b*np.outer(v, v @ A)
    A = A - b*np.outer(A @ v, v)
    return A[1:, 1:], A[0, 1:], v
