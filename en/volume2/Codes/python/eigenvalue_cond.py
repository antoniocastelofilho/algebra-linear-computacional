import numpy as np


def eigenvalue_cond(A):
    """Eigenvalues and their condition numbers. The rows
    of S^{-1} are the left eigenvectors, scaled so that
    y^H x = 1."""
    lam, S = np.linalg.eig(A)
    Y = np.linalg.inv(S)
    kappa = (np.linalg.norm(S, axis=0)
             * np.linalg.norm(Y, axis=1))
    return lam, kappa
