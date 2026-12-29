import numpy as np


def pagerank_potencia(L, alfa, tol):
    """L[i,j] = 1 se a página j aponta para a página
    i."""
    n = L.shape[0]
    c = L.sum(axis=0)       # links que saem de cada uma
    c[c == 0] = 1
    x = np.ones(n)/n
    for k in range(1, 1001):
        y = alfa*(L @ (x/c))
        y = y + (1 - y.sum())/n    # saltos e sem links
        d = abs(y - x).sum()
        x = y
        if d <= tol*(1 - alfa)/alfa:
            break
    return x, k
