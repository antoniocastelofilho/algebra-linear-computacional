from mpi4py import MPI
import numpy as np


def gc_paralelo(b, tol=1e-8, kmax=2000):
    """Gradientes conjugados para o Poisson no cubo. Os
    planos da malha são repartidos entre os processos, e b
    tem os deste processo, entre dois planos de zeros.
    """
    com = MPI.COMM_WORLD
    p = com.rank
    baixo = p - 1 if p > 0 else MPI.PROC_NULL
    cima = p + 1 if p < com.size - 1 else MPI.PROC_NULL

    def produto(v):                  # w = A v
        com.Sendrecv(v[1], baixo, 0, v[-1], cima)
        com.Sendrecv(v[-2], cima, 0, v[0], baixo)
        w = 6*v[1:-1] - v[:-2] - v[2:]
        w[:, 1:] -= v[1:-1, :-1]
        w[:, :-1] -= v[1:-1, 1:]
        w[:, :, 1:] -= v[1:-1, :, :-1]
        w[:, :, :-1] -= v[1:-1, :, 1:]
        return w

    def escalar(u, v):               # soma as partes
        return com.allreduce(np.vdot(u, v))

    x = np.zeros_like(b)
    r = b[1:-1].copy()
    q = b.copy()                 # direção, com vizinhos
    rr = r0 = escalar(r, r)
    if r0 == 0:                  # b = 0
        return x, 0
    for k in range(1, kmax + 1):
        w = produto(q)
        t = rr/escalar(q[1:-1], w)
        x[1:-1] += t*q[1:-1]
        r -= t*w
        novo = escalar(r, r)
        if novo <= tol**2*r0:
            break
        q[1:-1] = r + novo/rr*q[1:-1]
        rr = novo
    return x, k
