import numpy as np


def lsqr(prod, prodt, b, tol, kmax):
    """LSQR: mínimos quadrados pela bidiagonalização de
    Golub-Kahan-Lanczos, a partir de x = 0. Devolve x e a
    lista das normas do resíduo b - A x.
    """
    fi = np.linalg.norm(b)
    normas = [fi]
    v = prodt(b)
    if not v.any():              # b = 0 ou A^T b = 0
        return v, normas
    u = b / fi
    alfa = np.linalg.norm(v) / fi
    v = v / fi / alfa
    x = np.zeros(len(v))
    d = v
    rho = alfa
    alvo = tol * alfa * fi
    for k in range(kmax):
        u = prod(v) - alfa * u           # coluna k de B
        beta = np.linalg.norm(u)
        if beta > 0:                 # beta = 0: A x = b
            u = u / beta
        z = prodt(u) - beta * v
        alfa = np.linalg.norm(z)
        t = np.hypot(rho, beta)          # rotação
        c, s = rho / t, beta / t
        x = x + c * fi / t * d
        fi = s * fi                   # |fi| = ||b - A x||
        normas.append(fi)
        if fi * alfa * abs(c) <= alvo:   # ||A^T r||
            break
        v = z / alfa
        d = v - s * alfa / t * d
        rho = -c * alfa
    return x, normas
