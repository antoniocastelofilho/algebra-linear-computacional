import scipy.sparse as sp

from interp_rigida import interp_rigida


def hierarquia_rigida(A, V, m, minimo):
    """Níveis do multigrid, como em hierarquia, em que cada
    P reproduz as colunas de V no seu nível. A matriz tem
    m incógnitas por ponto."""
    niveis = []
    while A.shape[0] > minimo:
        P, V = interp_rigida(A, V, m)
        niveis.append((A, P))
        A = sp.csr_matrix(P.T @ A @ P)
        m = V.shape[1]
    niveis.append((A.toarray(), None))
    return niveis
