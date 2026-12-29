import numpy as np


def pcg(prod, solve, b, x, tol, kmax):
    """Preconditioned conjugate gradients, where
    prod(p) = A p and solve(r) = M^{-1} r, with A and M
    positive definite. Returns x and the number of steps.
    """
    r = b - prod(x)
    z = solve(r)
    p = z
    rho = r @ z
    target = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.linalg.norm(r) <= target:
            return x, k
        q = prod(p)
        alpha = rho / (p @ q)
        x = x + alpha * p
        r = r - alpha * q
        z = solve(r)
        rho, old = r @ z, rho
        p = z + rho / old * p            # beta p
    return x, kmax
