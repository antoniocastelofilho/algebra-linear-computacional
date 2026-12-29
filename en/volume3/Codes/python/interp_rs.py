import numpy as np
import scipy.sparse as sp
from strong import strong
from coarse_points import coarse_points


def interp_rs(A, theta=0.25):
    """Classical interpolation: a fine point gets the
    average of the coarse ones on which it depends
    strongly, with weights proportional to the entries
    of A.
    """
    S = strong(A, theta)
    g = coarse_points(S)
    F = S.multiply(A) @ sp.diags(g * 1.0)
    total = np.asarray(F.sum(axis=1)).ravel()
    g[(total == 0) & (g == 0)] = 1   # no neighbor
    d = A.diagonal()
    off = np.asarray(A.sum(axis=1)).ravel() - d
    fine = g == 0
    c = np.zeros(len(d))
    c[fine] = -off[fine] / (total[fine] * d[fine])
    P = sp.diags(c) @ F + sp.diags(g * 1.0)
    return sp.csr_matrix(sp.csc_matrix(P)[:, g == 1])
