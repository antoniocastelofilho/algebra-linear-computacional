import numpy as np
import scipy.sparse as sp
from fortes import fortes
from grossos import grossos


def interp_rs(A, teta=0.25):
    """Interpolação clássica: um ponto fino recebe a
    média dos grossos de que depende muito, com pesos
    proporcionais às entradas de A.
    """
    S = fortes(A, teta)
    g = grossos(S)
    F = S.multiply(A) @ sp.diags(g * 1.0)
    soma = np.asarray(F.sum(axis=1)).ravel()
    g[(soma == 0) & (g == 0)] = 1    # fino sem vizinho
    d = A.diagonal()
    fora = np.asarray(A.sum(axis=1)).ravel() - d
    fino = g == 0
    c = np.zeros(len(d))
    c[fino] = -fora[fino] / (soma[fino] * d[fino])
    P = sp.diags(c) @ F + sp.diags(g * 1.0)
    return sp.csr_matrix(sp.csc_matrix(P)[:, g == 1])
