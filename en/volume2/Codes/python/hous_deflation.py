import numpy as np
from householder import householder


def hous_deflation(A, x):
    """H_v A H_v = [lam w^T; 0 B], with A x = lam x.
    Returns B, w, and v; v recovers the eigenvectors of
    A."""
    v, _ = householder(x)
    b = 2 / (v @ v)
    A = A - b*np.outer(v, v @ A)
    A = A - b*np.outer(A @ v, v)
    return A[1:, 1:], A[0, 1:], v
