import numpy as np


def chebyshev(prod, solve, b, rho, tol, kmax):
    """Chebyshev acceleration of x + M^{-1} r, starting
    from x = 0; prod(x) = A x and solve(r) = M^{-1} r.
    The eigenvalues of I - M^{-1} A are in [-rho, rho].
    Returns x and the number of steps.
    """
    y = np.zeros(len(b))                 # x_0
    x = solve(b)                         # x_1
    omega = 2.0
    target = tol * np.linalg.norm(b)
    for k in range(1, kmax):
        r = b - prod(x)
        if np.linalg.norm(r) <= target:
            return x, k
        omega = 1 / (1 - rho**2 * omega / 4)
        x, y = y + omega * (x + solve(r) - y), x
    return x, kmax
