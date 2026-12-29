import numpy as np
from householder import householder
from sim_hous import sim_hous


def francis_step(H, Q, p, q, s, t):
    """Implicit double step on the block of indices p to
    q, q >= p+2; s and t: sum and product of the two
    shifts."""
    H, Q = H.copy(), Q.copy()
    x = np.array([
        H[p, p]*(H[p, p] - s) + t + H[p, p+1]*H[p+1, p],
        H[p+1, p]*(H[p, p] + H[p+1, p+1] - s),
        H[p+1, p]*H[p+2, p+1]])
    for k in range(p, q):
        i = slice(k, min(k+3, q+1))
        v, _ = householder(x)
        sim_hous(H, Q, v, i, max(k-1, 0), min(k+4, q+1))
        if k > p:
            H[k+1:i.stop, k-1] = 0
        # the next bulge
        x = H[k+1:min(k+4, q+1), k].copy()
    return H, Q
