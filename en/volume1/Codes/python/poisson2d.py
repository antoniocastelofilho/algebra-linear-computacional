import numpy as np

import scipy.sparse as sp
from scipy.linalg import solveh_banded


def poisson2d(f, n):
    """Solves -Laplacian(u) = f on (0,1)^2, u = 0 on the
    boundary, by finite differences on an n x n grid of
    interior points. Returns the values U and the matrix
    A."""
    h = 1 / (n + 1)
    t = np.arange(1, n + 1) * h
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], (n, n))
    I = sp.identity(n)
    A = (sp.kron(I, T) + sp.kron(T, I)) / h**2
    X, Y = np.meshgrid(t, t, indexing='ij')
    b = f(X, Y).flatten(order='F')       # natural order
    B = np.zeros((n + 1, n**2))      # lower band of A
    for k in (0, 1, n):
        B[k, :n**2-k] = A.diagonal(-k)
    u = solveh_banded(B, b, lower=True)  # A = G G^T
    return u.reshape((n, n), order='F'), A
