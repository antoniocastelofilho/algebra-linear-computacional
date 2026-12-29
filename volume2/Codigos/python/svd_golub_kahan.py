import numpy as np
from bidiag_hous import bidiag_hous
from rot_givens import rot_givens


def svd_golub_kahan(A):
    """A = U[:, :n] diag(s) V^T; A é m x n, m >= n."""
    eps = np.finfo(float).eps
    d, f, U, V = bidiag_hous(A)
    n, passos = len(d), 0
    q = n - 1
    tol = eps*max(abs(np.append(d, f)))
    while q > 0:
        p = q
        while p > 0:
            g = eps*(abs(d[p-1]) + abs(d[p]))
            if abs(f[p-1]) <= max(g, eps*tol):
                f[p-1] = 0
                break
            p -= 1
        if p == q:
            q -= 1
            continue
        passos += 1
        if min(abs(d[p:q+1])) <= tol:   # tau = 0
            x, y = d[p], f[p]
        else:                      # Wilkinson, em B^T B
            g = f[q-2] if q-1 > p else 0
            a1, a2 = d[q-1]**2 + g*g, d[q]**2 + f[q-1]**2
            b, h = d[q-1]*f[q-1], (a1 - a2)/2
            r = np.hypot(h, b)
            tau = a2 - b*b/(h + r if h >= 0 else h - r)
            x, y = d[p] - tau/d[p], f[p]
        for k in range(p, q):
            i = slice(k, k+2)
            c, s = rot_givens(x, y)     # colunas k e k+1
            G = np.array([[c, s], [-s, c]])
            if k > p:
                f[k-1] = c*x + s*y
            d[k], f[k] = c*d[k] + s*f[k], c*f[k] - s*d[k]
            z, d[k+1] = s*d[k+1], c*d[k+1]
            V[:, i] = V[:, i] @ G.T
            c, s = rot_givens(d[k], z)  # linhas k e k+1
            G = np.array([[c, s], [-s, c]])
            d[k] = c*d[k] + s*z
            t = c*d[k+1] - s*f[k]
            f[k], d[k+1] = c*f[k] + s*d[k+1], t
            U[:, i] = U[:, i] @ G.T
            if k < q-1:                 # a saliência
                x, y = f[k], s*f[k+1]
                f[k+1] *= c
    V[:, d < 0] *= -1
    j = np.argsort(-abs(d))
    U[:, :n] = U[:, j]
    return U, abs(d)[j], V[:, j], passos
