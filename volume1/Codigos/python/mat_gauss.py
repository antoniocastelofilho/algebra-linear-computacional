import numpy as np


def mat_gauss(A, k):
    """Matriz de Gauss que zera a coluna k de A abaixo da
    diagonal: I - l e^T, com e o vetor canônico dessa
    coluna. Supõe A[k, k] != 0."""
    n = A.shape[0]
    l = np.zeros(n)
    l[k+1:] = A[k+1:, k] / A[k, k]
    e = np.zeros(n)
    e[k] = 1
    return np.eye(n) - np.outer(l, e)
