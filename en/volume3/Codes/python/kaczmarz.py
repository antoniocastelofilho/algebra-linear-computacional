import numpy as np


def kaczmarz(A, b, x, order, omega=1):
    """Projects x onto the hyperplane of each equation, in
    the given order. Each correction is multiplied by
    omega. Returns the new x.
    """
    x = np.array(x, dtype=float)
    for i in order:
        a = A[i, :]
        x += omega * (b[i] - a @ x) / (a @ a) * a
    return x
