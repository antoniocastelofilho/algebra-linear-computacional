import numpy as np


def companheira(c):
    """Matriz companheira de p(t) = t^n + c[n-1] t^(n-1)
    + ... + c[1] t + c[0]."""
    n = len(c)
    C = np.diag(np.ones(n-1), -1)
    C[:, -1] -= c
    return C
