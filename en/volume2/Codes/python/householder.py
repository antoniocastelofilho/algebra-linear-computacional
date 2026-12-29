import numpy as np


def householder(x):
    """Returns v and alpha such that H_v x = alpha e_1,
    with H_v = I - 2 v v^T / (v^T v). If x = 0, returns v
    = 0 and alpha = 0: use H_v = I."""
    sigma = -1 if x[0] >= 0 else 1
    alpha = sigma * np.linalg.norm(x)
    v = np.array(x, dtype=float)
    v[0] = x[0] - alpha
    return v, alpha
