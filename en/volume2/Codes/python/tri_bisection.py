import numpy as np
from count_smaller import count_smaller


def tri_bisection(a, b, k, tol):
    """The k-th smallest eigenvalue, k = 1, 2, ..., n."""
    eps = np.finfo(float).eps
    r = np.zeros(len(a))            # Gershgorin radii
    r[1:] += abs(b)
    r[:-1] += abs(b)
    e, f = min(a - r), max(a + r)
    while f - e > tol + 2*eps*max(abs(e), abs(f)):
        x = (e + f)/2
        if count_smaller(a, b, x) >= k:
            f = x
        else:
            e = x
    return (e + f)/2
