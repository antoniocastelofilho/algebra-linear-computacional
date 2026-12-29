import numpy as np


def potencia(A, x, tol, kmax):
    """Método da potência. Para quando ||Ax - lam x|| é
    menor que tol |lam|."""
    x = x / np.linalg.norm(x)
    for k in range(1, kmax+1):
        y = A @ x
        lam = np.vdot(x, y)
        if np.linalg.norm(y - lam*x) <= tol*abs(lam):
            break
        x = y / np.linalg.norm(y)
    return lam, x, k
