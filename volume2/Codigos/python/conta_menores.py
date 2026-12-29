import numpy as np


def conta_menores(a, b, tau):
    """Número de autovalores menores que tau da matriz
    tridiagonal com diagonal a e subdiagonal b."""
    b2 = np.concatenate(([0.0], np.square(b)))
    minimo = np.finfo(float).tiny*max(1, b2.max())
    m, d = 0, 1.0
    for ai, bi in zip(a, b2):
        d = ai - tau - bi/d
        if abs(d) < minimo:
            d = -minimo
        if d < 0:
            m += 1
    return m
