import numpy as np


def grau_minimo(A):
    """Ordenação de grau mínimo: elimina, a cada passo, o
    vértice com menos vizinhos no grafo de eliminação."""
    S = A != 0
    n = S.shape[0]
    p = np.zeros(n, dtype=int)
    g = np.sum(S, axis=0).astype(float)  # grau + 1
    for k in range(n):
        j = np.argmin(g)
        p[k] = j
        S[j, j] = False
        v = np.flatnonzero(S[:, j])      # vizinhos de j
        S[np.ix_(v, v)] = True
        S[j, :] = False
        S[:, j] = False
        g[v] = np.sum(S[:, v], axis=0)
        g[j] = np.inf                # j já foi eliminado
    return p
