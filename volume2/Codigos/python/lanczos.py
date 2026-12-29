import numpy as np


def lanczos(f, q, k, reort):
    """k passos de Lanczos, f(x) = A x, com
    reortogonalização opcional. T_k tem diagonal a e
    subdiagonal b[:-1]; b[-1] é o coeficiente do
    resíduo."""
    a, b = np.zeros(k), np.zeros(k)
    Q = np.zeros((len(q), k+1))
    Q[:, 0] = q / np.linalg.norm(q)
    ant, beta = 0, 0
    for j in range(k):
        w = f(Q[:, j]) - beta*ant
        a[j] = Q[:, j] @ w
        w = w - a[j]*Q[:, j]
        if reort:
            P = Q[:, :j+1]
            for vez in range(2):
                w = w - P @ (P.T @ w)
        b[j] = beta = np.linalg.norm(w)
        ant = Q[:, j]
        if beta == 0:
            break
        Q[:, j+1] = w / beta
    return a, b, Q
