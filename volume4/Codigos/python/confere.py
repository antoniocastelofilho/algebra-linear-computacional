import numpy as np
from scipy.linalg import lapack


def confere(A, b, x):
    """Confere uma solução calculada x de A x = b.
    Devolve o erro regressivo, uma estimativa de kappa(A)
    e a cota do erro relativo de x, na norma do máximo.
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
    cota = kappa * nr / (nA * nx) if nr > 0 else 0.0
    return eta, kappa, cota
