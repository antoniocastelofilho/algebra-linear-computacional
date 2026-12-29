import numpy as np
from sem_soma import sem_soma


def jordan_nilpotente(N):
    """N com zeros na diagonal e abaixo dela. Devolve a
    matriz de Jordan J = S^{-1} N S. Segue a demonstração
    e supõe aritmética exata."""
    J = np.array(N, float)
    n = len(J)
    S = np.eye(n)
    for r in range(n-2, -1, -1):
        # J[r+1:, r+1:] tem a forma de Jordan; f e u:
        # primeira e última linha de cada bloco
        f = [r+1] + [i for i in range(r+2, n)
                     if J[i-1, i] == 0]
        u = [i-1 for i in f[1:]] + [n-1]
        # passo 1: limpa a linha r
        for i in range(r+1, n):
            if i not in u:
                sem_soma(J, S, -J[r, i+1], r, i)
        q = [b for b in range(len(f)) if J[r, f[b]] != 0]
        if not q:
            continue
        # passo 2: o maior bloco
        p = max(q, key=lambda b: u[b] - f[b])
        g = J[r, f[p]]
        J[r, :] /= g
        J[:, r] *= g
        S[:, r] *= g
        # passo 3: empurra as outras entradas para fora
        for b in q:
            if b != p:
                g = J[r, f[b]]
                for s in range(u[b] - f[b] + 1):
                    sem_soma(J, S, g, f[p]+s, f[b]+s)
        # passo 4: reordena
        bloco = list(range(f[p], u[p]+1))
        v = list(range(r+1)) + bloco
        v += [i for i in range(r+1, n) if i not in bloco]
        J = J[np.ix_(v, v)]
        S = S[:, v]
    return J, S
