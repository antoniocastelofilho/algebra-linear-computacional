import numpy as np


def fgmres(prod, resolve, b, m, tol):
    """GMRES flexível, a partir de x = 0: resolve(q, k) =
    M_k^{-1} q pode mudar a cada passo k. Devolve x e a
    lista das normas dos resíduos.
    """
    Q = np.zeros((len(b), m + 1))
    Z = np.zeros((len(b), m))
    H = np.zeros((m + 1, m))
    normas = [np.linalg.norm(b)]
    if normas[0] == 0:
        return Z[:, 0], normas           # b = 0
    Q[:, 0] = b / normas[0]
    d = np.zeros(m + 1)
    d[0] = normas[0]
    for k in range(m):
        Z[:, k] = resolve(Q[:, k], k)
        r = prod(Z[:, k])
        for i in range(k + 1):
            H[i, k] = Q[:, i] @ r
            r = r - H[i, k] * Q[:, i]
        H[k+1, k] = np.linalg.norm(r)
        K = H[:k+2, :k+1]
        y = np.linalg.lstsq(K, d[:k+2], rcond=None)[0]
        normas.append(np.linalg.norm(d[:k+2] - K @ y))
        if normas[-1] <= tol * normas[0]:
            break
        Q[:, k+1] = r / H[k+1, k]
    return Z[:, :k+1] @ y, normas
