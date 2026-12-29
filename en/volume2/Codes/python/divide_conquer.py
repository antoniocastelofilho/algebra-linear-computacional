import numpy as np
from rank1_diag import rank1_diag


def divide_conquer(a, b):
    """Eigenvalues and eigenvectors of the tridiagonal
    matrix with diagonal a and subdiagonal b."""
    a = np.array(a, float)
    n = len(a)
    if n == 1:
        return a, np.eye(1)
    m = n//2
    rho = b[m-1]
    a[m-1] -= rho
    a[m] -= rho
    d1, Q1 = divide_conquer(a[:m], b[:m-1])
    d2, Q2 = divide_conquer(a[m:], b[m:])
    d, z = np.append(d1, d2), np.append(Q1[-1], Q2[0])
    lam, V = rank1_diag(d, z, rho)
    return lam, np.vstack([Q1 @ V[:m], Q2 @ V[m:]])
