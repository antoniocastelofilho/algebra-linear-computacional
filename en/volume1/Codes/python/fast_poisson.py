import numpy as np

from sine_transform import sine_transform


def fast_poisson(f, n):
    """Solves the same system as poisson2d with the sine
    transform, in O(n^2 log n) flops."""
    h = 1 / (n + 1)
    t = np.arange(1, n + 1) * h
    X, Y = np.meshgrid(t, t, indexing='ij')
    lam = 4 * np.sin(np.pi * t / 2)**2  # eigenvalues of T
    B = sine_transform(sine_transform(h**2 * f(X, Y)).T).T
    B /= lam[:, None] + lam              # lam_i + lam_j
    return sine_transform(sine_transform(B).T).T
