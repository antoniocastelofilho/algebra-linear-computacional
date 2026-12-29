import numpy as np
from scipy.linalg import solve_triangular


def tri_eigenvectors(T):
    """Eigenvectors of T, upper triangular with distinct
    diagonal entries: T X = X diag(T)."""
    n = len(T)
    X = np.eye(n, dtype=T.dtype)
    for k in range(1, n):
        M = T[:k, :k] - T[k, k]*np.eye(k)
        X[:k, k] = -solve_triangular(M, T[:k, k])
        X[:, k] /= np.linalg.norm(X[:, k])
    return X
