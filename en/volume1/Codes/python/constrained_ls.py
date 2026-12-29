import numpy as np

from qr_householder import qr_householder
from forward_subst import forward_subst
from ls_householder import ls_householder


def constrained_ls(A, b, C, d):
    """Solves min ||A x - b||_2 subject to C x = d, with C
    p x n of rank p < n and null(A) and null(C)
    intersecting only at zero."""
    p, n = C.shape
    Q, R = qr_householder(C.T)           # C^T = Q [R1; 0]
    y = forward_subst(R[:p, :p].T, d)  # R1^T y = d
    B = A @ Q                    # column reflections
    z = ls_householder(B[:, p:], b - B[:, :p] @ y)
    return Q @ np.concatenate([y, z])
