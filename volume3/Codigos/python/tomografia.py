import numpy as np
import scipy.sparse as sp


def tomografia(n, angulos, m):
    """Matriz da tomografia para uma imagem n x n, com m
    raios paralelos em cada ângulo. A entrada (i, j) é o
    comprimento aproximado do raio i dentro do pixel j.
    """
    t = np.linspace(-0.75, 0.75, 4 * n) * n
    s = (np.arange(m) + 0.5 - m / 2) * n / m
    passo = t[1] - t[0]
    S, T = np.meshgrid(s, t, indexing="ij")
    linhas, colunas = [], []
    for k, a in enumerate(angulos):
        X = S * np.cos(a) - T * np.sin(a) + n / 2
        Y = S * np.sin(a) + T * np.cos(a) + n / 2
        i = np.floor(Y).astype(int)
        j = np.floor(X).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        raio = np.nonzero(ok)[0] + k * m
        linhas.append(raio)
        colunas.append(i[ok] * n + j[ok])
    L = np.concatenate(linhas)
    C = np.concatenate(colunas)
    dados = (np.full(len(L), passo), (L, C))
    ordem = (m * len(angulos), n * n)
    return sp.csr_matrix(dados, shape=ordem)
