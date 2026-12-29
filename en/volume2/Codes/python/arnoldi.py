import numpy as np


def arnoldi(f, b, k):
    """Orthonormal basis Q of the Krylov space K_k(A, b),
    with A Q[:, :k] = Q H and H of size (k+1) x k.
    f(x) = A x."""
    eps = np.finfo(float).eps
    Q = np.zeros((len(b), k+1))
    H = np.zeros((k+1, k))
    Q[:, 0] = b / np.linalg.norm(b)
    for j in range(k):
        w = f(Q[:, j])
        P = Q[:, :j+1]
        for pas in range(2):     # orthogonalizes twice
            h = P.T @ w
            w = w - P @ h
            H[:j+1, j] += h
        beta = np.linalg.norm(w)
        if beta <= eps*np.linalg.norm(H[:, j]):
            return P, H[:j+1, :j+1]   # invariant subspace
        H[j+1, j] = beta
        Q[:, j+1] = w / beta
    return Q, H
