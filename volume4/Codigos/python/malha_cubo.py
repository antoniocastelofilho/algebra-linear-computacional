import numpy as np
from monta_arestas import monta_arestas


def malha_cubo(forma, coef=None):
    """Matriz de -div(c grad u), sem o fator 1/h^2, em uma malha
    com forma = (n1, n2) ou (n1, n2, n3). O arranjo coef traz
    o valor de c em cada ponto; no bordo, u = 0.
    """
    coef = np.ones(forma) if coef is None else coef
    num = np.arange(coef.size).reshape(forma)
    I, J, C, d = [], [], [], np.zeros(forma)
    for e in range(len(forma)):
        a, b = np.moveaxis(num, e, 0), np.moveaxis(coef, e, 0)
        I.append(a[:-1].ravel())
        J.append(a[1:].ravel())
        media = 2 * b[:-1] * b[1:] / (b[:-1] + b[1:])
        C.append(media.ravel())
        dd = np.moveaxis(d, e, 0)
        dd[0] += b[0]                # vizinho no bordo
        dd[-1] += b[-1]
    I, J, C = map(np.concatenate, (I, J, C))
    return monta_arestas(coef.size, I, J, C, d.ravel())
