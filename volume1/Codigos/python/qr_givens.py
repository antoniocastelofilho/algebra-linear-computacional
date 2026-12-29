import numpy as np

from rot_givens import rot_givens


def qr_givens(A):
    """Decomposição A = QR por rotações de Givens: a
    entrada (i,k) é zerada por G_{k,i}, que mistura as
    linhas k e i."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    Q = np.eye(m)
    for k in range(min(n, m - 1)):
        for i in range(k + 1, m):
            if R[i, k] != 0:
                c, s = rot_givens(R[k, k], R[i, k])
                G = np.array([[c, s], [-s, c]])
                R[[k, i], :] = G @ R[[k, i], :]
                R[i, k] = 0                  # zero exato
                Q[:, [k, i]] = Q[:, [k, i]] @ G.T
    return Q, R
