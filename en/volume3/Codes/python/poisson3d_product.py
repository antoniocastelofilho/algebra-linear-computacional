import numpy as np


def poisson3d_product(x, n):
    """Returns y = A x, with A the Poisson matrix on the
    cube, without storing A.
    """
    U = np.pad(x.reshape(n, n, n), 1)  # zero boundary
    k = slice(1, -1)        # interior points
    a = slice(0, -2)        # previous neighbors
    d = slice(2, None)      # next neighbors
    Y = 6 * U[k, k, k]
    Y -= U[a, k, k] + U[d, k, k]
    Y -= U[k, a, k] + U[k, d, k]
    Y -= U[k, k, a] + U[k, k, d]
    return Y.ravel()
