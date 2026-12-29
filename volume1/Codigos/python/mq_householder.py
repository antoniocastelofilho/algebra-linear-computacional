import numpy as np

from householder import householder
from subst_regressiva import subst_regressiva

import warnings


def mq_householder(A, b):
    """Resolve min ||A x - b||_2, com A m x n de posto n.
    As reflexões são aplicadas a A e a b, sem formar Q."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    m, n = A.shape
    for k in range(n):
        v, alfa = householder(A[k:, k])
        if np.linalg.norm(v) > 0:    # v = 0: coluna nula
            beta = 2 / (v @ v)
            A[k:, k:] -= beta * np.outer(v, v @ A[k:, k:])
            b[k:] -= beta * v * (v @ b[k:])
    R = np.triu(A[:n, :n])
    d = np.abs(np.diag(R))
    if min(d) <= n * np.finfo(float).eps * max(d):
        warnings.warn('posto numericamente incompleto')
    return subst_regressiva(R, b[:n])
