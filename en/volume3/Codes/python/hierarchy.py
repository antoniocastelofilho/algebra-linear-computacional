import scipy.sparse as sp


def hierarchy(A, build, min_size):
    """Multigrid levels: a list of pairs (A, P), from the
    fine to the coarse grid, with P = build(A). The last
    pair is (full A, None), with at most min_size unknowns
    or the first one that build does not make smaller.
    """
    levels = []
    while A.shape[0] > min_size:
        P = build(A)
        if P.shape[1] == A.shape[0]:
            break
        levels.append((A, P))
        A = sp.csr_matrix(P.T @ A @ P)
    levels.append((A.toarray(), None))
    return levels
