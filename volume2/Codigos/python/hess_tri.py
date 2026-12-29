import numpy as np
from rot_c import rot_c


def hess_tri(A, B):
    """Q^H A Z Hessenberg superior e Q^H B Z triangular
    superior; devolve as duas, Q e Z."""
    n = len(A)
    Q, B = np.linalg.qr(np.array(B, complex))
    A, Z = Q.conj().T @ A, np.eye(n, dtype=complex)
    for j in range(n-2):
        for i in range(n-1, j+1, -1):
            l = slice(i-1, i+1)
            # linhas: anula A[i,j] e cria B[i,i-1]
            G = rot_c(A[i-1, j], A[i, j])
            A[l], B[l] = G @ A[l], G @ B[l]
            Q[:, l] = Q[:, l] @ G.conj().T
            A[i, j] = 0
            # colunas: anula B[i,i-1]
            G = rot_c(B[i, i], -B[i, i-1]).conj().T
            for M in (A, B, Z):
                M[:, l] = M[:, l] @ G
            B[i, i-1] = 0
    return A, B, Q, Z
