import numpy as np


def monta_csr(A):
    """Formato CSR de A: devolve p, c, v. A linha i está
    em v[p[i]:p[i+1]], nas colunas c[p[i]:p[i+1]].
    """
    i, c = np.nonzero(A)       # percorre A por linhas
    v = A[i, c]
    nz = np.bincount(i, minlength=A.shape[0])
    p = np.concatenate(([0], np.cumsum(nz)))
    return p, c, v
