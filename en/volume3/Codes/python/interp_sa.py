import numpy as np
import scipy.sparse as sp
from aggregate import aggregate
from strong import strong


def interp_sa(A, theta=0.25):
    """Smoothed aggregation interpolation: one step of
    damped Jacobi on the piecewise constant columns.
    """
    ag = aggregate(strong(A, theta))
    n = len(ag)
    T = sp.csr_matrix((np.ones(n), (np.arange(n), ag)))
    DA = sp.diags(1 / A.diagonal()) @ A
    rho = abs(DA).sum(axis=1).max()     # bound of rho(DA)
    return sp.csr_matrix(T - (4 / 3 / rho) * (DA @ T))
