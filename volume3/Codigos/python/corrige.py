import numpy as np


def corrige(A, x, r, W, Z):
    """Corrige x na imagem de W, de modo que Z^T r = 0.
    Recebe r = b - A x; devolve x e r corrigidos.
    """
    V = A @ W
    y = np.linalg.solve(Z.T @ V, Z.T @ r)
    return x + W @ y, r - V @ y
