import numpy as np

from transf_senos import transf_senos


def poisson_rapida(f, n):
    """Resolve o mesmo sistema de poisson2d com a
    transformada de senos, em O(n^2 log n) flops."""
    h = 1 / (n + 1)
    t = np.arange(1, n + 1) * h
    X, Y = np.meshgrid(t, t, indexing='ij')
    lam = 4 * np.sin(np.pi * t / 2)**2  # autovalores de T
    B = transf_senos(transf_senos(h**2 * f(X, Y)).T).T
    B /= lam[:, None] + lam              # lam_i + lam_j
    return transf_senos(transf_senos(B).T).T
