import numpy as np
from hess_hous import hess_hous
from passo_francis import passo_francis
from separa_bloco2 import separa_bloco2


def schur_francis(A):
    """Forma de Schur real T = Q^T A Q, pelo algoritmo de
    Francis com deflação."""
    eps = np.finfo(float).eps
    T, Q = hess_hous(A)
    q = len(T) - 1
    passos = it = 0
    while q > 0:
        p = q               # procura subdiagonal nula
        while p > 0:
            g = abs(T[p-1, p-1]) + abs(T[p, p])
            if g == 0:
                g = np.linalg.norm(T, 1)
            if abs(T[p, p-1]) <= eps*g:
                T[p, p-1] = 0
                break
            p -= 1
        if p == q:          # autovalor isolado
            q, it = q-1, 0
        elif p == q-1:      # bloco 2x2 isolado
            T, Q = separa_bloco2(T, Q, p)
            q, it = q-2, 0
        else:
            it, passos = it+1, passos+1
            if it > 60:
                raise RuntimeError('sem convergência')
            if it % 10 == 0:    # translação excepcional
                w = abs(T[q, q-1]) + abs(T[q-1, q-2])
                s, t = 1.5*w, w*w
            else:
                (a, b), (c, d) = T[q-1:q+1, q-1:q+1]
                s, t = a + d, a*d - b*c
            T, Q = passo_francis(T, Q, p, q, s, t)
    return T, Q, passos
