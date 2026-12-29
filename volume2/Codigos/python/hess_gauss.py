import numpy as np


def hess_gauss(A):
    """H = S^{-1} A S Hessenberg superior, por matrizes
    de Gauss com pivoteamento."""
    H = np.array(A, float)
    n = len(H)
    S = np.eye(n)
    for k in range(n-2):
        p = k + 1 + np.argmax(abs(H[k+1:, k]))
        if H[p, k] != 0:
            # troca as linhas e as colunas k+1 e p
            H[[k+1, p], :] = H[[p, k+1], :]
            H[:, [k+1, p]] = H[:, [p, k+1]]
            S[:, [k+1, p]] = S[:, [p, k+1]]
            l = H[k+2:, k] / H[k+1, k]
            H[k+2:, k:] -= np.outer(l, H[k+1, k:])
            # a etapa das colunas não altera a coluna k
            H[:, k+1] += H[:, k+2:] @ l
            S[:, k+1] += S[:, k+2:] @ l
            H[k+2:, k] = 0
    return H, S
