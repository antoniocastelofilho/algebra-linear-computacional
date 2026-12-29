import numpy as np

from forward_subst import forward_subst
from back_subst import back_subst


def estimate_cond1(A, L, U, p):
    """Estimates kappa_1(A) from PA = LU, without forming
    the inverse (Hager's method, with Higham's test)."""
    n = A.shape[0]
    x = np.ones(n) / n
    g = 0
    for _ in range(5):                   # A y = x
        y = forward_subst(L, x[p])
        y = back_subst(U, y)
        g = max(g, np.linalg.norm(y, 1))
        xi = np.where(y >= 0, 1.0, -1.0)
        z = np.zeros(n)                  # A^T z = xi
        y = forward_subst(U.T, xi)
        z[p] = back_subst(L.T, y)
        j = np.argmax(np.abs(z))
        if abs(z[j]) <= z @ x:
            break
        x = np.zeros(n)                  # x = e_j
        x[j] = 1
    t = np.arange(n)                     # Higham's test
    w = (-1.0) ** t * (1 + t / max(n - 1, 1))
    y = back_subst(U, forward_subst(L, w[p]))
    g = max(g, 2 * np.linalg.norm(y, 1) / (3 * n))
    return np.linalg.norm(A, 1) * g
