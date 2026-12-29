import numpy as np


def ldlt_bk(A):
    """Decomposição PAP^T = L D L^T, com A simétrica e D
    diagonal por blocos 1x1 e 2x2 (Bunch-Kaufman). Devolve
    L, D e p, com A[np.ix_(p, p)] = L D L^T."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    p = np.arange(n)
    L = np.eye(n)
    D = np.zeros((n, n))
    alfa = (1 + np.sqrt(17)) / 8
    k = 0
    while k < n:
        s, r = 1, k                      # 1x1, sem troca
        if k < n - 1:
            i = k + 1 + np.argmax(np.abs(A[k+1:, k]))
            eta = abs(A[i, k])
            if abs(A[k, k]) < alfa * eta:
                col = np.abs(A[k:, i])
                col[i-k] = 0             # exclui a_{i,i}
                omega = np.max(col)
                if abs(A[k, k]) * omega < alfa * eta**2:
                    r = i            # 1x1, com troca, ou
                    if abs(A[i, i]) < alfa * omega:
                        s = 2        # 2x2
        j = k + s - 1
        A[[j, r], :] = A[[r, j], :]      # T_{j,r} A
        A[:, [j, r]] = A[:, [r, j]]      # A T_{j,r}
        L[[j, r], :k] = L[[r, j], :k]
        p[[j, r]] = p[[r, j]]
        K, I = slice(k, k + s), slice(k + s, n)
        D[K, K] = A[K, K]
        if np.any(D[K, K]):
            # W = C E^{-1} e S = B - C E^{-1} C^T
            W = np.linalg.solve(D[K, K], A[I, K].T).T
            L[I, K] = W
            S = A[I, I] - W @ A[I, K].T
            # copia o triângulo inferior: simetria exata
            A[I, I] = np.tril(S) + np.tril(S, -1).T
        k += s
    return L, D, p
