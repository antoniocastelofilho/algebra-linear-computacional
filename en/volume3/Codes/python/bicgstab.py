import numpy as np


def bicgstab(prod, b, x, tol, kmax):
    """BiCGSTAB for A x = b, with prod(p) = A p. Returns
    x and the number of steps (two products in each one).
    """
    r = b - prod(x)
    w = r                                # shadow residual
    p = r
    rho = w @ r
    target = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.linalg.norm(r) <= target:
            return x, k
        q = prod(p)
        alpha = rho / (w @ q)
        s = r - alpha * q                # BiCG step
        if np.linalg.norm(s) <= target:  # already there
            return x + alpha * p, k + 1
        t = prod(s)
        omega = (t @ s) / (t @ t)        # minimizes ||r||
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho, old = w @ r, rho
        beta = (rho / old) * (alpha / omega)
        p = r + beta * (p - omega * q)
    return x, kmax
