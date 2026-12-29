import numpy as np


def eliminacao_simbolica(A):
    """Número de entradas não nulas, abaixo da diagonal,
    de cada coluna do fator de Cholesky de A. Só usa o
    padrão de zeros de A."""
    S = A != 0
    n = S.shape[0]
    c = np.zeros(n, dtype=int)
    for k in range(n):
        v = k + 1 + np.flatnonzero(S[k+1:, k])
        c[k] = len(v)                # vizinhos ativos
        S[np.ix_(v, v)] = True       # ligados dois a dois
    return c
