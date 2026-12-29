import numpy as np


def gradconj(prod, b, x, tol, kmax):
    """Gradientes conjugados para A x = b, em que
    prod(p) = A p e A é positivo-definida. Devolve
    x e o número de passos.
    """
    r = b - prod(x)
    p = r
    rho = r @ r
    alvo = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.sqrt(rho) <= alvo:
            return x, k
        q = prod(p)
        alfa = rho / (p @ q)
        x = x + alfa * p
        r = r - alfa * q
        rho, antigo = r @ r, rho
        p = r + rho / antigo * p         # beta p
    return x, kmax
