import numpy as np
import scipy.sparse as sp


def strong(A, theta):
    """Strong connections: S[i, j] = 1 if i depends
    strongly on j, that is, -a_ij >= theta max_k (-a_ik).
    """
    C = sp.coo_matrix(A)
    v = np.where(C.row != C.col, -C.data, 0.0)
    largest = np.zeros(A.shape[0])
    np.maximum.at(largest, C.row, v)
    s = (v > 0) & (v >= theta * largest[C.row])
    data = (np.ones(s.sum()), (C.row[s], C.col[s]))
    return sp.csr_matrix(data, shape=A.shape)
