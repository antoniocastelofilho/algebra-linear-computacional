import numpy as np


def minres(prod, b, tol, kmax):
    """MINRES para A x = b, A simétrica, com prod(q) = A q
    e x_0 = 0. Devolve x e o número de passos.
    """
    x = np.zeros(len(b))
    q0 = d0 = d1 = x                 # vetores anteriores
    beta = np.linalg.norm(b)
    q = b / beta
    alvo = tol * beta
    g, beta = beta, 0.0
    c0, s0, c, s = 1.0, 0.0, 1.0, 0.0  # rotações
    for k in range(kmax):
        if abs(g) <= alvo:
            return x, k
        v = prod(q) - beta * q0          # Lanczos
        alfa = q @ v
        v = v - alfa * q
        prox = np.linalg.norm(v)
        t3 = s0 * beta                   # coluna k de R
        t2 = c * c0 * beta + s * alfa
        t1 = c * alfa - s * c0 * beta
        c0, s0 = c, s
        rho = np.hypot(t1, prox)
        c, s = t1 / rho, prox / rho
        d0, d1 = d1, (q - t2 * d1 - t3 * d0) / rho
        x = x + c * g * d1
        g = -s * g                       # |g| = ||r_k||
        if prox > 0:
            q0, q = q, v / prox
        beta = prox
    return x, kmax
