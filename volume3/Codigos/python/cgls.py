import numpy as np


def cgls(prod, prodt, b, tol, kmax):
    """Gradientes conjugados em A^T A x = A^T b, sem
    formar A^T A: prod(p) = A p e prodt(r) = A^T r. Parte
    de x = 0; devolve x e o número de passos.
    """
    r = np.array(b, dtype=float)
    s = prodt(r)
    x = np.zeros(len(s))
    p = s
    rho = s @ s
    alvo = tol * np.sqrt(rho)
    for k in range(kmax):
        if np.sqrt(rho) <= alvo:
            return x, k
        q = prod(p)
        alfa = rho / (q @ q)
        x = x + alfa * p
        r = r - alfa * q             # resíduo de A x = b
        s = prodt(r)                     # A^T r
        rho, antigo = s @ s, rho
        p = s + rho / antigo * p
    return x, kmax
