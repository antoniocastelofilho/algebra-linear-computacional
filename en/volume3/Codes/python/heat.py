import scipy.sparse as sp
from pcg import pcg


def heat(A, u, tau, steps, solve, tol):
    """Heat equation u' = -A u by implicit Euler: at each
    step, (I + tau A) u_new = u. Returns u and the total
    number of conjugate gradient steps.
    """
    B = sp.csr_matrix(sp.identity(len(u)) + tau * A)
    total = 0
    for _ in range(steps):
        u, k = pcg(lambda p: B @ p, solve, u, u,
                        tol, 1000)
        total += k
    return u, total
