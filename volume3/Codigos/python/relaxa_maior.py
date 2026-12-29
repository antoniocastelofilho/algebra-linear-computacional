import numpy as np
from relaxa import relaxa


def relaxa_maior(A, x, r, tol, kmax):
    """Relaxação com a escolha de Southwell: em cada passo,
    o maior r_i^2/a_{i,i}. Devolve x, r e o número de passos.
    """
    d = np.diag(A)
    alvo = tol * np.linalg.norm(r)
    k = 0
    while np.linalg.norm(r) > alvo and k < kmax:
        i = np.argmax(r**2 / d)
        x, r = relaxa(A, x, r, [i])
        k += 1
    return x, r, k
