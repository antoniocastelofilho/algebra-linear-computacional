import numpy as np
from rot_givens import rot_givens


def qr_tridiag(a, b, Q):
    """Autovalores d da matriz tridiagonal (a, b); as
    colunas de Q dão os autovetores, se Q vem de
    tridiag_hous."""
    eps = np.finfo(float).eps
    a, b, Q = (np.array(M, float) for M in (a, b, Q))
    q, passos = len(a) - 1, 0
    while q > 0:
        p = q
        while p > 0:
            g = abs(a[p-1]) + abs(a[p])
            if abs(b[p-1]) <= eps*g:
                b[p-1] = 0
                break
            p -= 1
        if p == q:
            q -= 1
            continue
        passos += 1
        d = (a[q-1] - a[q])/2           # Wilkinson
        r = np.hypot(d, b[q-1])
        r = d + r if d >= 0 else d - r
        tau = a[q] - b[q-1]**2/r
        x, y = a[p] - tau, b[p]
        for k in range(p, q):
            c, s = rot_givens(x, y)
            if k > p:
                b[k-1] = c*x + s*y
            # as linhas k e k+1; depois, as colunas
            w, z = c*a[k] + s*b[k], c*b[k] + s*a[k+1]
            u, t = -s*a[k] + c*b[k], -s*b[k] + c*a[k+1]
            a[k], a[k+1] = c*w + s*z, c*t - s*u
            b[k] = c*z - s*w
            if k < q-1:                 # a saliência
                x, y = b[k], s*b[k+1]
                b[k+1] *= c
            G = np.array([[c, s], [-s, c]])
            Q[:, k:k+2] = Q[:, k:k+2] @ G.T
    return a, Q, passos
