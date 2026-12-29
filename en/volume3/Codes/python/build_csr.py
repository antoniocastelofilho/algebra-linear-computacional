import numpy as np


def build_csr(A):
    """CSR format of A: returns p, c, v. Row i is in
    v[p[i]:p[i+1]], in the columns c[p[i]:p[i+1]].
    """
    i, c = np.nonzero(A)       # goes through A by rows
    v = A[i, c]
    nz = np.bincount(i, minlength=A.shape[0])
    p = np.concatenate(([0], np.cumsum(nz)))
    return p, c, v
