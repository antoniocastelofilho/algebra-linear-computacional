import numpy as np


def cgls(prod, prodt, b, tol, kmax):
    """Conjugate gradients on A^T A x = A^T b, without
    forming A^T A: prod(p) = A p and prodt(r) = A^T r.
    Starts from x = 0; returns x and the number of steps.
    """
    r = np.array(b, dtype=float)
    s = prodt(r)
    x = np.zeros(len(s))
    p = s
    rho = s @ s
    target = tol * np.sqrt(rho)
    for k in range(kmax):
        if np.sqrt(rho) <= target:
            return x, k
        q = prod(p)
        alpha = rho / (q @ q)
        x = x + alpha * p
        r = r - alpha * q            # residual of A x = b
        s = prodt(r)                     # A^T r
        rho, old = s @ s, rho
        p = s + rho / old * p
    return x, kmax
