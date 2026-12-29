import numpy as np


def chebyshev(prod, resolve, b, rho, tol, kmax):
    """Aceleração de Chebyshev de x + M^{-1} r, a partir
    de x = 0, com prod(x) = A x e resolve(r) = M^{-1} r.
    Os autovalores de I - M^{-1} A estão em [-rho, rho].
    Devolve x e o número de passos.
    """
    y = np.zeros(len(b))                 # x_0
    x = resolve(b)                       # x_1
    omega = 2.0
    alvo = tol * np.linalg.norm(b)
    for k in range(1, kmax):
        r = b - prod(x)
        if np.linalg.norm(r) <= alvo:
            return x, k
        omega = 1 / (1 - rho**2 * omega / 4)
        x, y = y + omega * (x + resolve(r) - y), x
    return x, kmax
