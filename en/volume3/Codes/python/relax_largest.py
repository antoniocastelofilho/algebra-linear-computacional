import numpy as np
from relax import relax


def relax_largest(A, x, r, tol, kmax):
    """Relaxation with Southwell's choice: at each step,
    the largest r_i^2/a_{i,i}. Returns x, r, and the
    number of steps.
    """
    d = np.diag(A)
    target = tol * np.linalg.norm(r)
    k = 0
    while np.linalg.norm(r) > target and k < kmax:
        i = np.argmax(r**2 / d)
        x, r = relax(A, x, r, [i])
        k += 1
    return x, r, k
