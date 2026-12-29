import scipy.sparse as sp


def poisson3d(n):
    """Matriz de Poisson no cubo, sem o fator 1/h^2:
    I x I x T + I x T x I + T x I x I (produtos de Kronecker).
    """
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    I = sp.identity(n)
    A = sp.kron(I, sp.kron(I, T))
    A = A + sp.kron(I, sp.kron(T, I))
    A = A + sp.kron(T, sp.kron(I, I))
    return sp.csr_matrix(A)
