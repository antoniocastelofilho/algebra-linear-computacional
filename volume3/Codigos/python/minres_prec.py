import numpy as np


def minres_prec(prod, resolve, b, tol, kmax):
    """MINRES precondicionado, a partir de x = 0, com A
    simétrica, prod(z) = A z e resolve(r) = M^{-1} r, com
    M positivo-definida. Para quando a norma de M^{-1} do
    resíduo é tol vezes a de b. Devolve x e os passos.
    """
    x = np.zeros(len(b))
    q0 = d0 = d1 = x                 # vetores anteriores
    z = resolve(b)
    beta = np.sqrt(b @ z)
    alvo = tol * beta
    if beta == 0:
        return x, 0
    q, z = b / beta, z / beta        # z = M^{-1} q
    g, beta = beta, 0.0
    c0, s0, c, s = 1.0, 0.0, 1.0, 0.0  # rotações
    for k in range(kmax):
        if abs(g) <= alvo:
            return x, k
        v = prod(z) - beta * q0          # Lanczos
        alfa = z @ v
        v = v - alfa * q
        y = resolve(v)
        prox = np.sqrt(max(v @ y, 0.0))
        t3 = s0 * beta                   # coluna k de R
        t2 = c * c0 * beta + s * alfa
        t1 = c * alfa - s * c0 * beta
        c0, s0 = c, s
        rho = np.hypot(t1, prox)
        c, s = t1 / rho, prox / rho
        d0, d1 = d1, (z - t2 * d1 - t3 * d0) / rho
        x = x + c * g * d1
        g = -s * g
        if prox > 0:
            q0, q, z = q, v / prox, y / prox
        beta = prox
    return x, kmax
