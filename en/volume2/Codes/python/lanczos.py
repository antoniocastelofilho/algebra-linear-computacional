import numpy as np


def lanczos(f, q, k, reorth):
    """k Lanczos steps, f(x) = A x, with optional
    reorthogonalization. T_k has diagonal a and
    subdiagonal b[:-1]; b[-1] is the coefficient of the
    residual."""
    a, b = np.zeros(k), np.zeros(k)
    Q = np.zeros((len(q), k+1))
    Q[:, 0] = q / np.linalg.norm(q)
    prev, beta = 0, 0
    for j in range(k):
        w = f(Q[:, j]) - beta*prev
        a[j] = Q[:, j] @ w
        w = w - a[j]*Q[:, j]
        if reorth:
            P = Q[:, :j+1]
            for pas in range(2):
                w = w - P @ (P.T @ w)
        b[j] = beta = np.linalg.norm(w)
        prev = Q[:, j]
        if beta == 0:
            break
        Q[:, j+1] = w / beta
    return a, b, Q
