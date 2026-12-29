import numpy as np
from scipy.linalg import lapack


def sistema_lapack(A, b):
    """Resolve A x = b com a rotina especialista xGESVX,
    que equilibra, decompõe, refina e estima erros. Dá
    x, kappa_1(A), a cota do erro relativo de x (ferr) e o
    erro regressivo por componentes (berr).
    """
    r = lapack.dgesvx(A, b, fact="E")
    x, rcond, ferr, berr, info = r[-5:]
    n = len(b)
    if 0 < info <= n:
        raise ValueError(f"o pivô {info} é nulo")
    if info == n + 1:
        print("aviso: A é singular em ponto flutuante")
    return x.ravel(), 1 / rcond, ferr[0], berr[0]
