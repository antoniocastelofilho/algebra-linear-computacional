import numpy as np


def lanczos_reinicio(f, b, p, m, tol):
    """p autovalores de maior módulo de A simétrica, f(x)
    = A x, com no máximo m+1 vetores guardados (m > p +
    1)."""
    eps = np.finfo(float).eps
    Q, T = np.zeros((len(b), m+1)), np.zeros((m, m))
    Q[:, 0] = b / np.linalg.norm(b)
    j0 = nprod = 0
    for ciclo in range(1000):
        for j in range(j0, m):
            w = f(Q[:, j])
            nprod += 1
            P = Q[:, :j+1]
            h = P.T @ w
            w = w - P @ h
            g = P.T @ w
            w = w - P @ g
            T[:j+1, j] = h + g
            beta = np.linalg.norm(w)
            if beta <= eps*np.linalg.norm(T[:j+1, j]):
                m, beta = j+1, 0    # espaço invariante
                break
            Q[:, j+1] = w / beta
            if j < m-1:
                T[j, j+1] = beta
        T = np.triu(T[:m, :m])
        t, S = np.linalg.eigh(T + np.triu(T, 1).T)
        i = np.argsort(-abs(t))
        t, S = t[i], S[:, i]
        if np.all(beta*abs(S[-1, :p]) <= tol*abs(t[0])):
            return t[:p], Q[:, :m] @ S[:, :p], nprod
        l = p + (m - p)//2     # vetores conservados
        Q[:, :l] = Q[:, :m] @ S[:, :l]
        Q[:, l] = Q[:, m]
        T = np.zeros((m, m))
        T[:l, :l] = np.diag(t[:l])
        j0 = l
    raise RuntimeError('sem convergência')
