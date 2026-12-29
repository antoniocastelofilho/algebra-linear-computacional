import numpy as np


def kaczmarz(A, b, x, ordem, omega=1):
    """Projeta x sobre o hiperplano de cada equação,
    na ordem dada. Cada correção é multiplicada por omega.
    Devolve o novo x.
    """
    x = np.array(x, dtype=float)
    for i in ordem:
        a = A[i, :]
        x += omega * (b[i] - a @ x) / (a @ a) * a
    return x
