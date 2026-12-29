import numpy as np


def gram_schmidt(A, modificado):
    """Gram-Schmidt clássico (modificado = False)
    ou modificado (modificado = True)."""
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for k in range(n):
        v = np.array(A[:, k], dtype=float)
        for j in range(k):
            if modificado:
                R[j, k] = Q[:, j] @ v        # atualizada
            else:
                R[j, k] = Q[:, j] @ A[:, k]  # original
            v -= R[j, k] * Q[:, j]
        R[k, k] = np.linalg.norm(v)
        Q[:, k] = v / R[k, k]
    return Q, R
