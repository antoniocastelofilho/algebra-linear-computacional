import numpy as np
from posto1_diag import posto1_diag


def dividir_conquistar(a, b):
    """Autovalores e autovetores da matriz tridiagonal
    com diagonal a e subdiagonal b."""
    a = np.array(a, float)
    n = len(a)
    if n == 1:
        return a, np.eye(1)
    m = n//2
    rho = b[m-1]
    a[m-1] -= rho
    a[m] -= rho
    d1, Q1 = dividir_conquistar(a[:m], b[:m-1])
    d2, Q2 = dividir_conquistar(a[m:], b[m:])
    d, z = np.append(d1, d2), np.append(Q1[-1], Q2[0])
    lam, V = posto1_diag(d, z, rho)
    return lam, np.vstack([Q1 @ V[:m], Q2 @ V[m:]])
