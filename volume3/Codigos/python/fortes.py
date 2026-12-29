import numpy as np
import scipy.sparse as sp


def fortes(A, teta):
    """Conexões fortes: S[i, j] = 1 se i depende muito de
    j, isto é, -a_ij >= teta max_k (-a_ik).
    """
    C = sp.coo_matrix(A)
    v = np.where(C.row != C.col, -C.data, 0.0)
    maior = np.zeros(A.shape[0])
    np.maximum.at(maior, C.row, v)
    s = (v > 0) & (v >= teta * maior[C.row])
    dados = (np.ones(s.sum()), (C.row[s], C.col[s]))
    return sp.csr_matrix(dados, shape=A.shape)
