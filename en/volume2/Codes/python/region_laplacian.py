import numpy as np
from scipy.sparse import coo_array, eye_array


def region_laplacian(M, h):
    """Discrete Laplacian (with the sign changed) at the
    grid points where M is True; the border of M must be
    False."""
    n = M.sum()
    num = -np.ones(M.shape, int)
    num[M] = np.arange(n)          # numbers the points
    i = np.append(num[:-1, :], num[:, :-1])
    j = np.append(num[1:, :], num[:, 1:])
    k = (i >= 0) & (j >= 0)        # pairs of neighbors
    data = np.ones(k.sum())
    W = coo_array((data, (i[k], j[k])), shape=(n, n))
    A = (4*eye_array(n) - W - W.T)/h**2
    return A.tocsc(), num
