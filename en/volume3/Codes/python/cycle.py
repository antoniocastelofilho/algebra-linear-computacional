import numpy as np


def cycle(levels, b, x, nu, gamma, omega):
    """One multigrid cycle, V (gamma = 1) or W
    (gamma = 2), with nu steps of damped Jacobi before and
    nu after the correction. Returns the new x.
    """
    A, P = levels[0]
    if P is None:
        return np.linalg.solve(A, b)
    d = omega / A.diagonal()
    for _ in range(nu):
        x = x + d * (b - A @ x)
    r = P.T @ (b - A @ x)                # restriction
    y = np.zeros(len(r))
    for _ in range(gamma):
        y = cycle(levels[1:], r, y, nu, gamma, omega)
    x = x + P @ y                        # correction
    for _ in range(nu):
        x = x + d * (b - A @ x)
    return x
