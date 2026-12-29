import scipy.sparse as sp


def interpola(m, d):
    """Interpolação linear da malha com m pontos por eixo
    para a de 2m + 1 pontos, em dimensão d.
    """
    k = 2 * m + 1
    pesos = [0.5, 1.0, 0.5]
    B = sp.diags(pesos, [0, -1, -2], shape=(k, k))
    P1 = sp.csc_matrix(B)[:, :-1:2]      # colunas ímpares
    P = P1
    for _ in range(d - 1):
        P = sp.kron(P, P1)
    return sp.csr_matrix(P)
