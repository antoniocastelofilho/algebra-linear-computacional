import numpy as np


def expm_pade(A):
    """Exponential of A by scaling, Pade approximation of
    degree 6, and squaring."""
    n, r = len(A), 6
    s, norm = 0, np.linalg.norm(A, 1)
    while norm > 0.5:
        norm, s = norm/2, s + 1
    A = A / 2**s
    c, X = 1.0, np.eye(n)
    N, D = np.eye(n), np.eye(n)
    for j in range(1, r+1):
        c = c*(r-j+1)/(j*(2*r-j+1))
        X = A @ X
        N = N + c*X
        D = D + (-1)**j*c*X
    E = np.linalg.solve(D, N)
    for k in range(s):
        E = E @ E
    return E
