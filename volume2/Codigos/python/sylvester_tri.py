import numpy as np


def sylvester_tri(A, B, C):
    """Resolve A X - X B = C, com A e B triangulares
    superiores sem autovalores em comum."""
    m, n = C.shape
    X = np.zeros((m, n))
    for j in range(n):
        f = C[:, j] + X[:, :j] @ B[:j, j]
        for i in range(m-1, -1, -1):
            g = f[i] - A[i, i+1:] @ X[i+1:, j]
            X[i, j] = g / (A[i, i] - B[j, j])
    return X
