import numpy as np


def prod_csr(p, c, v, x):
    """Devolve y = A x, com A no formato CSR."""
    m = len(p) - 1
    y = np.zeros(m)
    for i in range(m):
        for k in range(p[i], p[i+1]):
            y[i] += v[k] * x[c[k]]
    return y
