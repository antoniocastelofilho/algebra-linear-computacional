import numpy as np


def maxdescida(prod, b, x, tol, kmax):
    """Máxima descida para A x = b, com A positivo-definida
    e prod(r) = A r. Devolve x e o número de passos.
    """
    r = b - prod(x)
    alvo = tol * np.linalg.norm(b)
    for k in range(kmax):
        if np.linalg.norm(r) <= alvo:
            return x, k
        q = prod(r)
        alfa = (r @ r) / (r @ q)
        x = x + alfa * r
        r = r - alfa * q
    return x, kmax
