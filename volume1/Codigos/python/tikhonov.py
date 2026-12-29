import numpy as np

from mq_householder import mq_householder


def tikhonov(A, b, mu):
    """Resolve min ||A x - b||_2^2 + mu^2 ||x||_2^2, com
    mu > 0, por Householder na matriz aumentada
    [A; mu I]."""
    n = A.shape[1]
    A = np.vstack([A, mu * np.eye(n)])
    b = np.concatenate([b, np.zeros(n)])
    return mq_householder(A, b)
