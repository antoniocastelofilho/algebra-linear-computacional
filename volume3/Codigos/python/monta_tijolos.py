import numpy as np
import scipy.sparse as sp

from tijolo_elastico import tijolo_elastico


def monta_tijolos(P, T, Y, nu):
    """Matriz de rigidez K de uma malha de tijolos, com módulo
    de Young Y[e]. As incógnitas do ponto i são 3i, 3i+1 e
    3i+2. Monta 20000 tijolos de cada vez."""
    N = 3 * len(P)
    K = sp.csr_matrix((N, N))
    for k in range(0, len(T), 20000):
        t = T[k:k+20000]
        Ke = tijolo_elastico(P[t], Y[k:k+20000], nu)[0]
        g = (3 * t[:, :, None] + np.arange(3)).reshape(-1, 24)
        i, j = np.repeat(g, 24, axis=1), np.tile(g, 24)
        K += sp.csr_matrix((Ke.ravel(), (i.ravel(), j.ravel())),
                           (N, N))
    return K
