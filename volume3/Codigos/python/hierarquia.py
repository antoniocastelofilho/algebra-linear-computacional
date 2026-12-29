import scipy.sparse as sp


def hierarquia(A, constroi, minimo):
    """Níveis do multigrid: uma lista de pares (A, P), da
    malha fina à grossa, com P = constroi(A). O último par
    é (A cheia, None), com no máximo minimo incógnitas,
    ou o primeiro em que constroi não reduz o tamanho.
    """
    niveis = []
    while A.shape[0] > minimo:
        P = constroi(A)
        if P.shape[1] == A.shape[0]:
            break
        niveis.append((A, P))
        A = sp.csr_matrix(P.T @ A @ P)
    niveis.append((A.toarray(), None))
    return niveis
