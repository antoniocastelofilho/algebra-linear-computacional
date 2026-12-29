import numpy as np
import pyamg
import scipy.sparse.linalg as ssl


def cg_amg(A, b, tol=1e-8, kmax=200):
    """Conjugate gradients with one V-cycle of algebraic
    multigrid as preconditioner. Returns x, the number of
    steps and the relative residual, computed at the end.
    """
    h = pyamg.smoothed_aggregation_solver(A)
    M = h.aspreconditioner(cycle="V")
    steps = []
    x, info = ssl.cg(A, b, rtol=tol, maxiter=kmax, M=M,
                     callback=steps.append)
    if info != 0:
        print("warning: did not converge; info =", info)
    r = np.linalg.norm(b - A @ x)
    if r > 0:                        # r = 0 if b = 0
        r /= np.linalg.norm(b)
    return x, len(steps), r
