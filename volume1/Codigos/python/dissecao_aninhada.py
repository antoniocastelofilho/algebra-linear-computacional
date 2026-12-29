import numpy as np


def dissecao_aninhada(V):
    """Ordenação por dissecção aninhada de uma malha
    retangular; V[i, j] é o número do vértice na posição
    (i, j)."""
    if V.shape[0] > V.shape[1]:
        V = V.T
    n = V.shape[1]
    if n <= 2:
        return V.flatten(order='F')
    m = (n - 1) // 2             # coluna separadora
    return np.concatenate([dissecao_aninhada(V[:, :m]),
                           dissecao_aninhada(V[:, m+1:]),
                           V[:, m]])
