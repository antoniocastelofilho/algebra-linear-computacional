import numpy as np


def levinson_toeplitz(t, b):
    """Solves T x = b, with T symmetric positive definite
    Toeplitz with first column t. Returns x and the pivots
    beta of T = L D L^T."""
    n = len(b)
    x = np.array([b[0] / t[0]])
    y = np.zeros(0)
    beta = np.zeros(n)
    beta[0] = t[0]
    for k in range(1, n):
        r = t[k-1:0:-1]              # t[k-1], ..., t[1]
        a = -(t[k] + r @ y) / beta[k-1]
        y = np.append(y + a * y[::-1], a)
        beta[k] = (1 - a**2) * beta[k-1]
        m = (b[k] - t[k:0:-1] @ x) / beta[k]
        x = np.append(x + m * y[::-1], m)
    return x, beta
