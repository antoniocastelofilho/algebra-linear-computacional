import numpy as np
from cycle import cycle


def full_multigrid(levels, b, k, nu, omega):
    """Full multigrid: solves on the coarse grid and, on
    each level, interpolates and does k V(nu, nu) cycles,
    with damped Jacobi. Returns x.
    """
    A, P = levels[0]
    if P is None:
        return np.linalg.solve(A, b)
    y = full_multigrid(levels[1:], P.T @ b, k, nu, omega)
    x = P @ y
    for _ in range(k):
        x = cycle(levels, b, x, nu, 1, omega)
    return x
