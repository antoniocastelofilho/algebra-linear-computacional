import numpy as np

from rot_givens import rot_givens


def qr_givens(A):
    """Decomposition A = QR by Givens rotations: entry
    (i,k) is zeroed by G_{k,i}, which combines rows k and
    i."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    Q = np.eye(m)
    for k in range(min(n, m - 1)):
        for i in range(k + 1, m):
            if R[i, k] != 0:
                c, s = rot_givens(R[k, k], R[i, k])
                G = np.array([[c, s], [-s, c]])
                R[[k, i], :] = G @ R[[k, i], :]
                R[i, k] = 0                  # exact zero
                Q[:, [k, i]] = Q[:, [k, i]] @ G.T
    return Q, R
