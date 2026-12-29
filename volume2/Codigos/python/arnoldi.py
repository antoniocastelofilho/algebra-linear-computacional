import numpy as np


def arnoldi(f, b, k):
    """Base ortonormal Q do espaço de Krylov K_k(A, b),
    com A Q[:, :k] = Q H, H de ordem (k+1) x k. f(x) = A
    x."""
    eps = np.finfo(float).eps
    Q = np.zeros((len(b), k+1))
    H = np.zeros((k+1, k))
    Q[:, 0] = b / np.linalg.norm(b)
    for j in range(k):
        w = f(Q[:, j])
        P = Q[:, :j+1]
        for vez in range(2):     # ortogonaliza duas vezes
            h = P.T @ w
            w = w - P @ h
            H[:j+1, j] += h
        beta = np.linalg.norm(w)
        if beta <= eps*np.linalg.norm(H[:, j]):
            return P, H[:j+1, :j+1]    # espaço invariante
        H[j+1, j] = beta
        Q[:, j+1] = w / beta
    return Q, H
