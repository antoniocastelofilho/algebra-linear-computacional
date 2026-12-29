import numpy as np


def agrega(S):
    """Divide os pontos em agregados de vizinhos fortes.
    Devolve o número do agregado de cada ponto.
    """
    n = S.shape[0]
    viz = np.split(S.indices, S.indptr[1:-1])
    ag = np.full(n, -1)
    m = 0
    for i in range(n):               # vizinhanças livres
        if np.all(ag[viz[i]] < 0) and ag[i] < 0:
            ag[viz[i]] = ag[i] = m
            m += 1
    antes = ag.copy()
    for i in range(n):               # junta os que sobram
        if ag[i] < 0:
            perto = antes[viz[i]]
            if np.any(perto >= 0):
                ag[i] = perto[perto >= 0][0]
    for i in range(n):                   # agregados novos
        if ag[i] < 0:
            livres = viz[i][ag[viz[i]] < 0]
            ag[livres] = ag[i] = m
            m += 1
    return ag
