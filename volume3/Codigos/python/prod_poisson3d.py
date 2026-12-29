import numpy as np


def prod_poisson3d(x, n):
    """Devolve y = A x, com A a matriz de Poisson no cubo,
    sem guardar A.
    """
    U = np.pad(x.reshape(n, n, n), 1)  # borda nula
    k = slice(1, -1)        # pontos interiores
    a = slice(0, -2)        # vizinhos anteriores
    d = slice(2, None)      # vizinhos seguintes
    Y = 6 * U[k, k, k]
    Y -= U[a, k, k] + U[d, k, k]
    Y -= U[k, a, k] + U[k, d, k]
    Y -= U[k, k, a] + U[k, k, d]
    return Y.ravel()
