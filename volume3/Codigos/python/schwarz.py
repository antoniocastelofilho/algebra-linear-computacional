import numpy as np


def schwarz(A, conjuntos):
    """Schwarz aditivo: devolve a função que leva r em
    sum_i W_i (W_i^T A W_i)^{-1} W_i^T r, em que W_i são
    as colunas de I com índices em conjuntos[i].
    """
    G = [np.linalg.cholesky(A[np.ix_(S, S)])
         for S in conjuntos]

    def resolve(r):
        z = np.zeros(len(r))
        for S, Gi in zip(conjuntos, G):
            y = np.linalg.solve(Gi, r[S])
            z[S] += np.linalg.solve(Gi.T, y)
        return z

    return resolve
