import numpy as np


def saddle_prec(solve_f, solve_s, B):
    """Preconditioner M = [F B'; 0 -S] of a saddle point.
    solve_f(r) = F^{-1} r and solve_s(r) = S^{-1} r are
    exact or approximate. Returns the function
    r -> M^{-1} r.
    """
    n = B.shape[1]

    def solve(r):
        p = -solve_s(r[n:])
        u = solve_f(r[:n] - B.T @ p)
        return np.concatenate([u, p])

    return solve
