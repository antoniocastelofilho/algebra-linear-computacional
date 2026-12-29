import numpy as np


def newton_picard(residuo, matriz, resolve, x, m, tol):
    """Resolve R(x) = 0 pelas correções x - J^{-1} R(x).
    Os m primeiros passos usam J = matriz(x, False), de
    Picard; os outros, J = matriz(x, True), de Newton.
    resolve(J, r) resolve o sistema linear. Devolve x e as
    normas de R.
    """
    r = residuo(x)
    normas = [np.linalg.norm(r)]
    while normas[-1] > tol*normas[0] and len(normas) < 30:
        J = matriz(x, len(normas) > m)
        x = x - resolve(J, r)
        r = residuo(x)
        normas.append(np.linalg.norm(r))
    return x, normas
