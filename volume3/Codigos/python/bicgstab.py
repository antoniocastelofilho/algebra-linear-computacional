import numpy as np


def bicgstab(prod, b, x, tol, kmax):
    """BiCGSTAB para A x = b, com prod(p) = A p. Devolve
    x e o número de passos (dois produtos em cada um).
    """
    r = b - prod(x)
    w = r                                # resíduo sombra
    p = r
    rho = w @ r
    alvo = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.linalg.norm(r) <= alvo:
            return x, k
        q = prod(p)
        alfa = rho / (w @ q)
        s = r - alfa * q                 # passo de BiCG
        if np.linalg.norm(s) <= alvo:    # já chegou
            return x + alfa * p, k + 1
        t = prod(s)
        omega = (t @ s) / (t @ t)        # minimiza ||r||
        x = x + alfa * p + omega * s
        r = s - omega * t
        rho, antigo = w @ r, rho
        beta = (rho / antigo) * (alfa / omega)
        p = r + beta * (p - omega * q)
    return x, kmax
