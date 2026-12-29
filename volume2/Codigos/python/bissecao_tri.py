import numpy as np
from conta_menores import conta_menores


def bissecao_tri(a, b, k, tol):
    """O k-ésimo menor autovalor, k = 1, 2, ..., n."""
    eps = np.finfo(float).eps
    r = np.zeros(len(a))            # raios de Gershgorin
    r[1:] += abs(b)
    r[:-1] += abs(b)
    e, f = min(a - r), max(a + r)
    while f - e > tol + 2*eps*max(abs(e), abs(f)):
        x = (e + f)/2
        if conta_menores(a, b, x) >= k:
            f = x
        else:
            e = x
    return (e + f)/2
