import numpy as np

from mq_householder import mq_householder


def ajuste_polinomial(t, y, grau):
    """Coeficientes c do polinômio c[0] + c[1] t + ... que
    melhor se ajusta aos pontos (t_i, y_i), por QR de
    Householder."""
    A = np.ones((len(t), grau + 1))
    for j in range(1, grau + 1):
        A[:, j] = A[:, j-1] * t          # Vandermonde
    return mq_householder(A, y)
