import numpy as np
import pyamg
import scipy.sparse.linalg as ssl


def cg_amg(A, b, tol=1e-8, kmax=200):
    """Gradientes conjugados com um ciclo V de multigrid
    algébrico como precondicionador. Devolve x, o número
    de passos e o resíduo relativo, calculado no fim.
    """
    h = pyamg.smoothed_aggregation_solver(A)
    M = h.aspreconditioner(cycle="V")
    passos = []
    x, info = ssl.cg(A, b, rtol=tol, maxiter=kmax, M=M,
                     callback=passos.append)
    if info != 0:
        print("aviso: não convergiu; info =", info)
    r = np.linalg.norm(b - A @ x)
    if r > 0:                        # r = 0 se b = 0
        r /= np.linalg.norm(b)
    return x, len(passos), r
