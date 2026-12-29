import numpy as np
from scipy.linalg import lapack


def lapack_system(A, b):
    """Solves A x = b with the expert routine xGESVX,
    which equilibrates, decomposes, refines and estimates
    errors. Gives x, kappa_1(A), the bound for the
    relative error of x (ferr) and the componentwise
    backward error (berr).
    """
    r = lapack.dgesvx(A, b, fact="E")
    x, rcond, ferr, berr, info = r[-5:]
    n = len(b)
    if 0 < info <= n:
        raise ValueError(f"pivot {info} is zero")
    if info == n + 1:
        print("warning: A is singular in floating point")
    return x.ravel(), 1 / rcond, ferr[0], berr[0]
