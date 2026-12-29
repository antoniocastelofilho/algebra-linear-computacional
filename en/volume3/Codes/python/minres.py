import numpy as np


def minres(prod, b, tol, kmax):
    """MINRES for A x = b, A symmetric, with prod(q) = A q
    and x_0 = 0. Returns x and the number of steps.
    """
    x = np.zeros(len(b))
    q0 = d0 = d1 = x                 # previous vectors
    beta = np.linalg.norm(b)
    q = b / beta
    target = tol * beta
    g, beta = beta, 0.0
    c0, s0, c, s = 1.0, 0.0, 1.0, 0.0  # rotations
    for k in range(kmax):
        if abs(g) <= target:
            return x, k
        v = prod(q) - beta * q0          # Lanczos
        alpha = q @ v
        v = v - alpha * q
        nxt = np.linalg.norm(v)
        t3 = s0 * beta                   # column k of R
        t2 = c * c0 * beta + s * alpha
        t1 = c * alpha - s * c0 * beta
        c0, s0 = c, s
        rho = np.hypot(t1, nxt)
        c, s = t1 / rho, nxt / rho
        d0, d1 = d1, (q - t2 * d1 - t3 * d0) / rho
        x = x + c * g * d1
        g = -s * g                       # |g| = ||r_k||
        if nxt > 0:
            q0, q = q, v / nxt
        beta = nxt
    return x, kmax
