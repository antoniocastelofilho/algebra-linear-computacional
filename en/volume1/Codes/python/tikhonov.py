import numpy as np

from ls_householder import ls_householder


def tikhonov(A, b, mu):
    """Solves min ||A x - b||_2^2 + mu^2 ||x||_2^2, with
    mu > 0, by Householder on the augmented matrix [A; mu
    I]."""
    n = A.shape[1]
    A = np.vstack([A, mu * np.eye(n)])
    b = np.concatenate([b, np.zeros(n)])
    return ls_householder(A, b)
