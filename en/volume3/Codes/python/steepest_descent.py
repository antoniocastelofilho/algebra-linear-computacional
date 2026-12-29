import numpy as np


def steepest_descent(prod, b, x, tol, kmax):
    """Steepest descent for A x = b, with A positive
    definite and prod(r) = A r. Returns x and the number
    of steps.
    """
    r = b - prod(x)
    target = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.linalg.norm(r) <= target:
            return x, k
        q = prod(r)
        alpha = (r @ r) / (r @ q)
        x = x + alpha * r
        r = r - alpha * q
    return x, kmax
