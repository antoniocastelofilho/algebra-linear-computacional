import numpy as np

from rot_givens import rot_givens
from forward_subst import forward_subst


def chol_downdate(G, x):
    """Given the Cholesky factor G of A, returns that of A
    - x x^T, which must be positive definite."""
    G = np.array(G, dtype=float)
    p = forward_subst(G, x)
    n, t = len(p), np.linalg.norm(p)
    if t >= 1:
        raise ValueError('not positive definite')
    r = np.sqrt((1 - t) * (1 + t))
    z = np.zeros(n)
    for k in range(n - 1, -1, -1):
        c, s = rot_givens(r, p[k])
        r = np.hypot(r, p[k])
        g = G[k:, k].copy()
        G[k:, k] = c * g - s * z[k:]  # column rotation
        z[k:] = c * z[k:] + s * g     # of (G z)
    return G                             # finally z = x
