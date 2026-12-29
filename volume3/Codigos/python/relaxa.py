import numpy as np


def relaxa(A, x, r, ordem):
    """Relaxação: anula uma coordenada de r de cada vez,
    na ordem dada. Recebe r = b - A x; devolve x e r.
    """
    x = np.array(x, dtype=float)
    r = np.array(r, dtype=float)
    for i in ordem:
        t = r[i] / A[i, i]
        x[i] += t
        r -= t * A[:, i]       # (I - m_i e_i^T) r
        r[i] = 0
    return x, r
