import scipy.sparse as sp
from gradprec import gradprec


def calor(A, u, tau, passos, resolve, tol):
    """Equação do calor u' = -A u por Euler implícito:
    em cada passo, (I + tau A) u_novo = u. Devolve u e o
    total de passos dos gradientes conjugados.
    """
    B = sp.csr_matrix(sp.identity(len(u)) + tau * A)
    total = 0
    for _ in range(passos):
        u, k = gradprec(lambda p: B @ p, resolve, u, u,
                        tol, 1000)
        total += k
    return u, total
