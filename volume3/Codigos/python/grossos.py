import heapq
import numpy as np
import scipy.sparse as sp


def grossos(S):
    """Escolhe os pontos grossos a partir das conexões
    fortes. Devolve um vetor: 1 para grosso, 0 para fino.
    """
    T = sp.csr_matrix(S.T)
    usa = np.split(S.indices, S.indptr[1:-1])
    usado = np.split(T.indices, T.indptr[1:-1])
    peso = np.diff(T.indptr)         # quantos usam j
    fila = [(-p, i) for i, p in enumerate(peso)]
    heapq.heapify(fila)
    tipo = np.full(S.shape[0], -1)       # -1: sem decisão
    while fila:
        p, i = heapq.heappop(fila)
        if tipo[i] >= 0 or -p != peso[i]:
            continue                     # item vencido
        tipo[i] = 1
        for j in usado[i]:
            if tipo[j] < 0:
                tipo[j] = 0
                for k in usa[j]:
                    if tipo[k] < 0:
                        peso[k] += 1
                        item = (-peso[k], k)
                        heapq.heappush(fila, item)
    return tipo
