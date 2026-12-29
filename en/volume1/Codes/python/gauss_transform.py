import numpy as np


def gauss_transform(A, k):
    """Gauss transformation that zeros column k of A below
    the diagonal: I - l e^T, with e the canonical vector
    of that column. Assumes A[k, k] != 0."""
    n = A.shape[0]
    l = np.zeros(n)
    l[k+1:] = A[k+1:, k] / A[k, k]
    e = np.zeros(n)
    e[k] = 1
    return np.eye(n) - np.outer(l, e)
