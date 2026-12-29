import numpy as np
from hess_tri import hess_tri
from rot_c import rot_c


def qz_simples(A, B):
    """Schur generalizada complexa: Q^H A Z = S, Q^H B Z
    = T."""
    eps = np.finfo(float).eps
    A, B, Q, Z = hess_tri(A, B)
    nA, nB = np.linalg.norm(A, 1), np.linalg.norm(B, 1)
    q, passos, it = len(A) - 1, 0, 0
    while q > 0:
        p = q
        while p > 0:
            if abs(A[p, p-1]) <= eps*nA:
                A[p, p-1] = 0
                break
            p -= 1
        if p == q:
            q, it = q-1, 0
            continue
        it, passos = it+1, passos+1
        if it > 60:
            raise RuntimeError('sem convergência')
        for k in range(p, q+1):
            if abs(B[k, k]) <= eps*nB:
                B[k, k] = 0
        x, y = A[p, p], A[p+1, p]
        if np.all(np.diag(B)[[p, q-1, q]] != 0):
            i = slice(q-1, q+1)  # bloco final de A B^{-1}
            M = np.linalg.solve(B[i, i].T, A[i, i].T).T
            e = np.linalg.eigvals(M)
            if it % 10 == 0:      # translação excepcional
                e = e + abs(M[1, 0])
            tau = e[np.argmin(abs(e - M[1, 1]))]
            x = x - tau*B[p, p]
        for k in range(p, q):
            l = slice(k, k+2)
            G = rot_c(x, y)       # linhas k e k+1
            A[l], B[l] = G @ A[l], G @ B[l]
            Q[:, l] = Q[:, l] @ G.conj().T
            if k > p:
                A[k+1, k-1] = 0
            # colunas k e k+1
            G = rot_c(B[k+1, k+1], -B[k+1, k]).conj().T
            for M in (A, B, Z):
                M[:, l] = M[:, l] @ G
            B[k+1, k] = 0
            if k < q-1:
                x, y = A[k+1, k], A[k+2, k]
    return A, B, Q, Z, passos
