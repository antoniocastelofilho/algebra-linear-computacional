import numpy as np


def equilibrate(A):
    """Returns B = diag(d) A and d, with d_i the power of
    2 closest (on a logarithmic scale) to the inverse of
    the sum of row i of |A|."""
    total = np.sum(np.abs(A), axis=1)
    d = 2.0 ** (-np.round(np.log2(total)))
    return d[:, None] * A, d         # row i times d[i]
