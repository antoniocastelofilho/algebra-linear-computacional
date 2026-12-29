import numpy as np


def tri_sylvester(A, B, C):
    """Solves A X - X B = C, with A and B upper triangular
    with no eigenvalue in common."""
    m, n = C.shape
    X = np.zeros((m, n))
    for j in range(n):
        f = C[:, j] + X[:, :j] @ B[:j, j]
        for i in range(m-1, -1, -1):
            g = f[i] - A[i, i+1:] @ X[i+1:, j]
            X[i, j] = g / (A[i, i] - B[j, j])
    return X
