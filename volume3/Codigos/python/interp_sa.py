import numpy as np
import scipy.sparse as sp
from agrega import agrega
from fortes import fortes


def interp_sa(A, teta=0.25):
    """Interpolação por agregação suavizada: um passo de
    Jacobi amortecido nas colunas constantes por partes.
    """
    ag = agrega(fortes(A, teta))
    n = len(ag)
    T = sp.csr_matrix((np.ones(n), (np.arange(n), ag)))
    DA = sp.diags(1 / A.diagonal()) @ A
    rho = abs(DA).sum(axis=1).max()      # cota de rho(DA)
    return sp.csr_matrix(T - (4 / 3 / rho) * (DA @ T))
