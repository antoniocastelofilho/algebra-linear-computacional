import numpy as np
from ciclo import ciclo


def completo(niveis, b, k, nu, omega):
    """Multigrid completo: resolve na malha grossa e, em
    cada nível, interpola e faz k ciclos V(nu, nu), com
    Jacobi amortecido. Devolve x.
    """
    A, P = niveis[0]
    if P is None:
        return np.linalg.solve(A, b)
    y = completo(niveis[1:], P.T @ b, k, nu, omega)
    x = P @ y
    for _ in range(k):
        x = ciclo(niveis, b, x, nu, 1, omega)
    return x
