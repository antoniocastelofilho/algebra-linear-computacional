import numpy as np

from triangulo_elastico import triangulo_elastico
from scipy.sparse import csc_matrix


def monta_rigidez(P, T, C):
    """Matriz de rigidez K, soma das rigidezes K_e dos
    triângulos T, com vértices nas linhas de P. As
    incógnitas do ponto i são 2i (horizontal) e 2i+1
    (vertical)."""
    i, j, v = [], [], []
    for t in T:
        Ke = triangulo_elastico(P[t], C)[0]
        g = np.column_stack([2*t, 2*t + 1]).flatten()
        i.append(np.repeat(g, 6))        # Z_e^T K_e Z_e
        j.append(np.tile(g, 6))
        v.append(Ke.flatten())
    i, j, v = map(np.concatenate, (i, j, v))
    N = 2 * len(P)
    return csc_matrix((v, (i, j)), (N, N))   # soma tudo
