from mpi4py import MPI
import numpy as np


def parallel_cg(b, tol=1e-8, kmax=2000):
    """Conjugate gradients for Poisson on the cube. The
    planes of the mesh are divided among the processes,
    and b has those of this one, between two planes of
    zeros.
    """
    comm = MPI.COMM_WORLD
    p = comm.rank
    down = p - 1 if p > 0 else MPI.PROC_NULL
    up = p + 1 if p < comm.size - 1 else MPI.PROC_NULL

    def product(v):                  # w = A v
        comm.Sendrecv(v[1], down, 0, v[-1], up)
        comm.Sendrecv(v[-2], up, 0, v[0], down)
        w = 6*v[1:-1] - v[:-2] - v[2:]
        w[:, 1:] -= v[1:-1, :-1]
        w[:, :-1] -= v[1:-1, 1:]
        w[:, :, 1:] -= v[1:-1, :, :-1]
        w[:, :, :-1] -= v[1:-1, :, 1:]
        return w

    def inner(u, v):                 # adds the parts
        return comm.allreduce(np.vdot(u, v))

    x = np.zeros_like(b)
    r = b[1:-1].copy()
    q = b.copy()            # direction, with neighbors
    rr = r0 = inner(r, r)
    if r0 == 0:             # b = 0
        return x, 0
    for k in range(1, kmax + 1):
        w = product(q)
        t = rr/inner(q[1:-1], w)
        x[1:-1] += t*q[1:-1]
        r -= t*w
        new = inner(r, r)
        if new <= tol**2*r0:
            break
        q[1:-1] = r + new/rr*q[1:-1]
        rr = new
    return x, k
