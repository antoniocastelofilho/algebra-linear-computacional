import numpy as np


def cond_autovalores(A):
    """Autovalores e seus números de condição. As linhas
    de S^{-1} são os autovetores à esquerda, com y^H x =
    1."""
    lam, S = np.linalg.eig(A)
    Y = np.linalg.inv(S)
    kappa = (np.linalg.norm(S, axis=0)
             * np.linalg.norm(Y, axis=1))
    return lam, kappa
