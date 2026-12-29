import numpy as np


def householder(x):
    """Devolve v e alfa tais que H_v x = alfa e_1, com
    H_v = I - 2 v v^T / (v^T v).
    Se x = 0, devolve v = 0 e alfa = 0: use H_v = I."""
    sigma = -1 if x[0] >= 0 else 1
    alfa = sigma * np.linalg.norm(x)
    v = np.array(x, dtype=float)
    v[0] = x[0] - alfa
    return v, alfa
