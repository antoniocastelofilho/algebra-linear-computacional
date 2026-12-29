import numpy as np
from scipy.linalg import lapack


def verify(A, b, x):
    """Verifies a computed solution x of A x = b. Returns
    the backward error, an estimate of kappa(A) and the
    bound for the relative error of x, in the max norm.
    """
    r = b - A @ x
    nA = np.linalg.norm(A, np.inf)
    nr = np.linalg.norm(r, np.inf)
    nx = np.linalg.norm(x, np.inf)
    nb = np.linalg.norm(b, np.inf)
    lu, p, info = lapack.dgetrf(A)       # P A = L U
    rc, info = lapack.dgecon(lu, nA, norm="I")
    kappa = 1 / rc if rc > 0 else np.inf
    eta = nr / (nA * nx + nb) if nr > 0 else 0.0
    bound = kappa * nr / (nA * nx) if nr > 0 else 0.0
    return eta, kappa, bound
