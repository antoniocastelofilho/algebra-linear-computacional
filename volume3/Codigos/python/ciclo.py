import numpy as np


def ciclo(niveis, b, x, nu, gama, omega):
    """Um ciclo do multigrid, em V (gama = 1) ou em W
    (gama = 2), com nu passos de Jacobi amortecido antes e
    nu depois da correção. Devolve o novo x.
    """
    A, P = niveis[0]
    if P is None:
        return np.linalg.solve(A, b)
    d = omega / A.diagonal()
    for _ in range(nu):
        x = x + d * (b - A @ x)
    r = P.T @ (b - A @ x)                # restrição
    y = np.zeros(len(r))
    for _ in range(gama):
        y = ciclo(niveis[1:], r, y, nu, gama, omega)
    x = x + P @ y                        # correção
    for _ in range(nu):
        x = x + d * (b - A @ x)
    return x
