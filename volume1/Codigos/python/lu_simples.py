import numpy as np


def lu_simples(A):
    """Decomposição A = LU, com L e U guardadas em uma só
    matriz F: L = np.tril(F, -1) + I e U = np.triu(F)."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    for k in range(n - 1):
        A[k+1:, k] /= A[k, k]                  # l_k
        A[k+1:, k+1:] -= np.outer(A[k+1:, k],
                                  A[k, k+1:])  # L_k A
    return A
