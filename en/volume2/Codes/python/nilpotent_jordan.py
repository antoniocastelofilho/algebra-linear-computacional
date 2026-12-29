import numpy as np
from sim_addition import sim_addition


def nilpotent_jordan(N):
    """N has zeros on and below the diagonal. Returns the
    Jordan matrix J = S^{-1} N S. Follows the proof and
    assumes exact arithmetic."""
    J = np.array(N, float)
    n = len(J)
    S = np.eye(n)
    for r in range(n-2, -1, -1):
        # J[r+1:, r+1:] has the Jordan form; f and u:
        # first and last row of each block
        f = [r+1] + [i for i in range(r+2, n)
                     if J[i-1, i] == 0]
        u = [i-1 for i in f[1:]] + [n-1]
        # step 1: clears row r
        for i in range(r+1, n):
            if i not in u:
                sim_addition(J, S, -J[r, i+1], r, i)
        q = [b for b in range(len(f)) if J[r, f[b]] != 0]
        if not q:
            continue
        # step 2: the largest block
        p = max(q, key=lambda b: u[b] - f[b])
        g = J[r, f[p]]
        J[r, :] /= g
        J[:, r] *= g
        S[:, r] *= g
        # step 3: pushes the other entries out
        for b in q:
            if b != p:
                g = J[r, f[b]]
                for s in range(u[b] - f[b] + 1):
                    sim_addition(J, S, g, f[p]+s, f[b]+s)
        # step 4: reorders
        block = list(range(f[p], u[p]+1))
        v = list(range(r+1)) + block
        v += [i for i in range(r+1, n) if i not in block]
        J = J[np.ix_(v, v)]
        S = S[:, v]
    return J, S
