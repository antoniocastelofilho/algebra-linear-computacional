import numpy as np


def power_method(A, x, tol, kmax):
    """Power method. Stops when ||A x - lam x|| is smaller
    than tol |lam|."""
    x = x / np.linalg.norm(x)
    for k in range(1, kmax+1):
        y = A @ x
        lam = np.vdot(x, y)
        if np.linalg.norm(y - lam*x) <= tol*abs(lam):
            break
        x = y / np.linalg.norm(y)
    return lam, x, k
