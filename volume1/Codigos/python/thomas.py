import numpy as np


def thomas(a, d, c, b):
    """Resolve T x = b, com T tridiagonal, sem
    pivoteamento. Na linha i de T estão a[i], d[i] e
    c[i], com a diagonal em d; a[0] não é usado."""
    d = np.array(d, dtype=float)
    x = np.array(b, dtype=float)
    n = len(d)
    for k in range(n - 1):
        l = a[k+1] / d[k]        # multiplicador de L_k
        d[k+1] -= l * c[k]
        x[k+1] -= l * x[k]
    x[n-1] /= d[n-1]
    for k in range(n - 2, -1, -1):
        x[k] = (x[k] - c[k] * x[k+1]) / d[k]
    return x
