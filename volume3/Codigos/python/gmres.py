import numpy as np


def gmres(prod, b, x, m, tol):
    """GMRES com no máximo m passos: Arnoldi e rotações
    de Givens, com prod(q) = A q. Devolve x e a lista das
    normas dos resíduos.
    """
    r = b - prod(x)
    g = np.zeros(m + 1)
    g[0] = np.linalg.norm(r)
    Q = np.zeros((len(b), m + 1))
    H = np.zeros((m + 1, m))
    G = []                               # rotações
    normas = [g[0]]
    k = 0
    while k < m and normas[-1] > tol * np.linalg.norm(b):
        Q[:, k] = r / np.linalg.norm(r)
        r = prod(Q[:, k])
        for i in range(k + 1):           # Gram-Schmidt
            H[i, k] = Q[:, i] @ r
            r = r - H[i, k] * Q[:, i]
        H[k+1, k] = np.linalg.norm(r)
        for i in range(k):           # rotações anteriores
            H[i:i+2, k] = G[i] @ H[i:i+2, k]
        c, s = H[k:k+2, k] / np.linalg.norm(H[k:k+2, k])
        G.append(np.array([[c, s], [-s, c]]))
        H[k:k+2, k] = G[k] @ H[k:k+2, k]
        g[k:k+2] = G[k] @ g[k:k+2]
        normas.append(abs(g[k+1]))
        k += 1
    y = np.linalg.solve(H[:k, :k], g[:k])
    return x + Q[:, :k] @ y, normas
