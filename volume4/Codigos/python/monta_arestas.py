import numpy as np
import scipy.sparse as sp


def monta_arestas(n, i, j, c, d):
    """A = diag(d) + soma de c_k (e_i - e_j)(e_i - e_j)^T,
    com i = i[k] e j = j[k]. Cada parcela tem 4 entradas;
    as repetidas são somadas na passagem para o CSR.
    """
    k = np.arange(n)
    lin = np.concatenate([i, j, i, j, k])
    col = np.concatenate([i, j, j, i, k])
    val = np.concatenate([c, c, -c, -c, d])
    A = sp.coo_array((val, (lin, col)), shape=(n, n))
    return A.tocsr()
