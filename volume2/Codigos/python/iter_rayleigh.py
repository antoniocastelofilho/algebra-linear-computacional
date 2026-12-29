import numpy as np


def iter_rayleigh(A, x, tol, kmax):
    """Iteração com o quociente de Rayleigh."""
    x = x / np.linalg.norm(x)
    for k in range(kmax+1):
        y = A @ x
        lam = np.vdot(x, y)
        r = np.linalg.norm(y - lam*x)
        if r <= tol*np.linalg.norm(A, 1):
            break
        z = np.linalg.solve(A - lam*np.eye(len(A)), x)
        x = z / np.linalg.norm(z)
    return lam, x, k
