import numpy as np
from tridiag_hous import tridiag_hous
from tridiag_qr import tridiag_qr


def fiedler(W):
    """Second smallest eigenvalue of the Laplacian and its
    eigenvector. W: adjacency matrix, symmetric."""
    L = np.diag(W.sum(axis=1)) - W
    d, Q, _ = tridiag_qr(*tridiag_hous(L))
    i = np.argsort(d)
    return Q[:, i[1]], d[i[1]]
