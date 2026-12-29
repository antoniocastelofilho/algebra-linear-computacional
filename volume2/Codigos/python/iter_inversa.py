import numpy as np
from scipy.linalg import lu_factor, lu_solve


def iter_inversa(A, tau, x, tol, kmax):
    """Iteração inversa com translação fixa tau. A - tau
    I é decomposta uma única vez, por lu_factor
    (SciPy)."""
    lu = lu_factor(A - tau*np.eye(len(A)))
    x = x / np.linalg.norm(x)
    for k in range(1, kmax+1):
        z = lu_solve(lu, x)
        x = z / np.linalg.norm(z)
        y = A @ x
        lam = np.vdot(x, y)
        r = np.linalg.norm(y - lam*x)
        if r <= tol*np.linalg.norm(A, 1):
            break
    return lam, x, k
