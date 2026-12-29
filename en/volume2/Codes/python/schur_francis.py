import numpy as np
from hess_hous import hess_hous
from francis_step import francis_step
from split_block2 import split_block2


def schur_francis(A):
    """Real Schur form T = Q^T A Q, by the Francis
    algorithm with deflation."""
    eps = np.finfo(float).eps
    T, Q = hess_hous(A)
    q = len(T) - 1
    steps = it = 0
    while q > 0:
        p = q               # looks for zero subdiagonal
        while p > 0:
            g = abs(T[p-1, p-1]) + abs(T[p, p])
            if g == 0:
                g = np.linalg.norm(T, 1)
            if abs(T[p, p-1]) <= eps*g:
                T[p, p-1] = 0
                break
            p -= 1
        if p == q:          # isolated eigenvalue
            q, it = q-1, 0
        elif p == q-1:      # isolated 2x2 block
            T, Q = split_block2(T, Q, p)
            q, it = q-2, 0
        else:
            it, steps = it+1, steps+1
            if it > 60:
                raise RuntimeError('no convergence')
            if it % 10 == 0:    # exceptional shift
                w = abs(T[q, q-1]) + abs(T[q-1, q-2])
                s, t = 1.5*w, w*w
            else:
                (a, b), (c, d) = T[q-1:q+1, q-1:q+1]
                s, t = a + d, a*d - b*c
            T, Q = francis_step(T, Q, p, q, s, t)
    return T, Q, steps
