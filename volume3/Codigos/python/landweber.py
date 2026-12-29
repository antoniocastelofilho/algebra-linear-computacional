import numpy as np


def landweber(prod, prodt, b, omega, kmax):
    """Iteração x <- x + omega A^T (b - A x), kmax vezes,
    a partir de x = 0, com 0 < omega < 2 / sigma_1^2.
    """
    x = 0 * prodt(b)
    for _ in range(kmax):
        x = x + omega * prodt(b - prod(x))
    return x
