import numpy as np


def gradprec(prod, resolve, b, x, tol, kmax):
    """Gradientes conjugados precondicionados, em que
    prod(p) = A p e resolve(r) = M^{-1} r, com A e M
    positivo-definidas. Devolve x e o número de passos.
    """
    r = b - prod(x)
    z = resolve(r)
    p = z
    rho = r @ z
    alvo = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.linalg.norm(r) <= alvo:
            return x, k
        q = prod(p)
        alfa = rho / (p @ q)
        x = x + alfa * p
        r = r - alfa * q
        z = resolve(r)
        rho, antigo = r @ z, rho
        p = z + rho / antigo * p         # beta p
    return x, kmax
