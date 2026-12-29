import numpy as np
from tridiag_hous import tridiag_hous
from qr_tridiag import qr_tridiag


def fiedler(W):
    """Segundo menor autovalor do laplaciano e seu
    autovetor. W: matriz de adjacência, simétrica."""
    L = np.diag(W.sum(axis=1)) - W
    d, Q, _ = qr_tridiag(*tridiag_hous(L))
    i = np.argsort(d)
    return Q[:, i[1]], d[i[1]]
