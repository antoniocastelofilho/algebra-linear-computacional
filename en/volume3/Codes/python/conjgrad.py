import numpy as np


def conjgrad(prod, b, x, tol, kmax):
    """Conjugate gradients for A x = b, where
    prod(p) = A p and A is positive definite. Returns
    x and the number of steps.
    """
    r = b - prod(x)
    p = r
    rho = r @ r
    target = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.sqrt(rho) <= target:
            return x, k
        q = prod(p)
        alpha = rho / (p @ q)
        x = x + alpha * p
        r = r - alpha * q
        rho, old = r @ r, rho
        p = r + rho / old * p            # beta p
    return x, kmax
