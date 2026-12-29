import numpy as np


def lsqr(prod, prodt, b, tol, kmax):
    """LSQR: least squares by the Golub-Kahan-Lanczos
    bidiagonalization, starting from x = 0. Returns x and
    the list of the norms of the residual b - A x.
    """
    phi = np.linalg.norm(b)
    norms = [phi]
    v = prodt(b)
    if not v.any():              # b = 0 or A^T b = 0
        return v, norms
    u = b / phi
    alpha = np.linalg.norm(v) / phi
    v = v / phi / alpha
    x = np.zeros(len(v))
    d = v
    rho = alpha
    target = tol * alpha * phi
    for k in range(kmax):
        u = prod(v) - alpha * u          # column k of B
        beta = np.linalg.norm(u)
        if beta > 0:                 # beta = 0: A x = b
            u = u / beta
        z = prodt(u) - beta * v
        alpha = np.linalg.norm(z)
        t = np.hypot(rho, beta)          # rotation
        c, s = rho / t, beta / t
        x = x + c * phi / t * d
        phi = s * phi                # |phi| = ||b - A x||
        norms.append(phi)
        if phi * alpha * abs(c) <= target:  # ||A^T r||
            break
        v = z / alpha
        d = v - s * alpha / t * d
        rho = -c * alpha
    return x, norms
