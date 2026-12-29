import numpy as np


def prec_minres(prod, solve, b, tol, kmax):
    """Preconditioned MINRES, starting from x = 0, with A
    symmetric, prod(z) = A z and solve(r) = M^{-1} r, with
    M positive definite. Stops when the M^{-1} norm of the
    residual is tol times that of b. Returns x and the
    number of steps.
    """
    x = np.zeros(len(b))
    q0 = d0 = d1 = x                 # previous vectors
    z = solve(b)
    beta = np.sqrt(b @ z)
    target = tol * beta
    if beta == 0:
        return x, 0
    q, z = b / beta, z / beta        # z = M^{-1} q
    g, beta = beta, 0.0
    c0, s0, c, s = 1.0, 0.0, 1.0, 0.0  # rotations
    for k in range(kmax):
        if abs(g) <= target:
            return x, k
        v = prod(z) - beta * q0          # Lanczos
        alpha = z @ v
        v = v - alpha * q
        y = solve(v)
        nxt = np.sqrt(max(v @ y, 0.0))
        t3 = s0 * beta                   # column k of R
        t2 = c * c0 * beta + s * alpha
        t1 = c * alpha - s * c0 * beta
        c0, s0 = c, s
        rho = np.hypot(t1, nxt)
        c, s = t1 / rho, nxt / rho
        d0, d1 = d1, (z - t2 * d1 - t3 * d0) / rho
        x = x + c * g * d1
        g = -s * g
        if nxt > 0:
            q0, q, z = q, v / nxt, y / nxt
        beta = nxt
    return x, kmax
