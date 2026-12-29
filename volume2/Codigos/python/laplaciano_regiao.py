import numpy as np
from scipy.sparse import coo_array, eye_array


def laplaciano_regiao(M, h):
    """Laplaciano discreto (com sinal trocado) nos pontos
    da malha em que M é True; a borda de M deve ser
    False."""
    n = M.sum()
    num = -np.ones(M.shape, int)
    num[M] = np.arange(n)          # numera os pontos
    i = np.append(num[:-1, :], num[:, :-1])
    j = np.append(num[1:, :], num[:, 1:])
    k = (i >= 0) & (j >= 0)        # pares de vizinhos
    dados = np.ones(k.sum())
    W = coo_array((dados, (i[k], j[k])), shape=(n, n))
    A = (4*eye_array(n) - W - W.T)/h**2
    return A.tocsc(), num
