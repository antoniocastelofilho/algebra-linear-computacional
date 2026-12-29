import numpy as np
from scipy.linalg import lu_factor, lu_solve


def precisao_mista(A, b, kmax=30):
    """Decompõe A em precisão simples e refina em dupla.
    Devolve x e o número de correções. Se elas não bastam
    para que o erro regressivo chegue a u sqrt(n), refaz
    tudo em dupla e devolve -1.
    """
    F = lu_factor(np.array(A, dtype=np.float32))
    tol = len(b)**0.5 * np.finfo(float).eps / 2
    nA = np.linalg.norm(A, np.inf)
    x = np.zeros(len(b))
    for k in range(kmax + 1):
        r = b - A @ x                # em dupla
        nr = abs(r).max()
        if nr <= tol * (nA * abs(x).max() + abs(b).max()):
            return x, max(k - 1, 0)
        d = lu_solve(F, np.float32(r / nr))
        x = x + nr * d               # d, em simples
    return lu_solve(lu_factor(A), b), -1
