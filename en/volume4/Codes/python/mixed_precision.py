import numpy as np
from scipy.linalg import lu_factor, lu_solve


def mixed_precision(A, b, kmax=30):
    """Decomposes A in single precision and refines in
    double. Returns x and the number of corrections. If
    they are not enough for the backward error to reach u
    sqrt(n), redoes it all in double and returns -1.
    """
    F = lu_factor(np.array(A, dtype=np.float32))
    tol = len(b)**0.5 * np.finfo(float).eps / 2
    nA = np.linalg.norm(A, np.inf)
    x = np.zeros(len(b))
    for k in range(kmax + 1):
        r = b - A @ x                # in double
        nr = abs(r).max()
        if nr <= tol * (nA * abs(x).max() + abs(b).max()):
            return x, max(k - 1, 0)
        d = lu_solve(F, np.float32(r / nr))
        x = x + nr * d               # d, in single
    return lu_solve(lu_factor(A), b), -1
