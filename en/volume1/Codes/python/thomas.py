import numpy as np


def thomas(a, d, c, b):
    """Solves T x = b, with T tridiagonal, without
    pivoting. Row i of T holds a[i], d[i], and c[i], with
    the diagonal in d; a[0] is not used."""
    d = np.array(d, dtype=float)
    x = np.array(b, dtype=float)
    n = len(d)
    for k in range(n - 1):
        l = a[k+1] / d[k]        # multiplier of L_k
        d[k+1] -= l * c[k]
        x[k+1] -= l * x[k]
    x[n-1] /= d[n-1]
    for k in range(n - 2, -1, -1):
        x[k] = (x[k] - c[k] * x[k+1]) / d[k]
    return x
