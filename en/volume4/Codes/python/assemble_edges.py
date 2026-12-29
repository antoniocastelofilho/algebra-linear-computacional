import numpy as np
import scipy.sparse as sp


def assemble_edges(n, i, j, c, d):
    """A = diag(d) + sum of c_k (e_i - e_j)(e_i - e_j)^T,
    with i = i[k] and j = j[k]. Each term has 4 entries;
    repeated ones are added in the conversion to CSR.
    """
    k = np.arange(n)
    row = np.concatenate([i, j, i, j, k])
    col = np.concatenate([i, j, j, i, k])
    val = np.concatenate([c, c, -c, -c, d])
    A = sp.coo_array((val, (row, col)), shape=(n, n))
    return A.tocsr()
