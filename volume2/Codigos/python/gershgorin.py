import numpy as np


def gershgorin(A):
    """Centros e raios dos discos de Gershgorin, por
    linhas."""
    c = np.diag(A)
    r = abs(A).sum(axis=1) - abs(c)
    return c, r
