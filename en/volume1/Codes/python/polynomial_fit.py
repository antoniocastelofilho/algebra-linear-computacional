import numpy as np

from ls_householder import ls_householder


def polynomial_fit(t, y, degree):
    """Coefficients c of the polynomial c[0] + c[1] t +
    ... that best fits the points (t_i, y_i), by
    Householder QR."""
    A = np.ones((len(t), degree + 1))
    for j in range(1, degree + 1):
        A[:, j] = A[:, j-1] * t          # Vandermonde
    return ls_householder(A, y)
