import numpy as np

from householder import householder
from back_subst import back_subst

import warnings


def ls_householder(A, b):
    """Solves min ||A x - b||_2, with A m x n of rank n.
    The reflections are applied to A and b, without
    forming Q."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    m, n = A.shape
    for k in range(n):
        v, alpha = householder(A[k:, k])
        if np.linalg.norm(v) > 0:    # v = 0: zero column
            beta = 2 / (v @ v)
            A[k:, k:] -= beta * np.outer(v, v @ A[k:, k:])
            b[k:] -= beta * v * (v @ b[k:])
    R = np.triu(A[:n, :n])
    d = np.abs(np.diag(R))
    if min(d) <= n * np.finfo(float).eps * max(d):
        warnings.warn('numerically rank deficient')
    return back_subst(R, b[:n])
