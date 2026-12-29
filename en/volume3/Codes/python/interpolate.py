import scipy.sparse as sp


def interpolate(m, d):
    """Linear interpolation from the grid with m points
    per axis to that of 2m + 1 points, in d dimensions.
    """
    k = 2 * m + 1
    weights = [0.5, 1.0, 0.5]
    B = sp.diags(weights, [0, -1, -2], shape=(k, k))
    P1 = sp.csc_matrix(B)[:, :-1:2]      # odd columns
    P = P1
    for _ in range(d - 1):
        P = sp.kron(P, P1)
    return sp.csr_matrix(P)
