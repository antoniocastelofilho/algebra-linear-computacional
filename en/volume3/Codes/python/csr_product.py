import numpy as np


def csr_product(p, c, v, x):
    """Returns y = A x, with A in the CSR format."""
    m = len(p) - 1
    y = np.zeros(m)
    for i in range(m):
        for k in range(p[i], p[i+1]):
            y[i] += v[k] * x[c[k]]
    return y
