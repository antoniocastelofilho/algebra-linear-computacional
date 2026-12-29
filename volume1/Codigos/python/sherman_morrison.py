from subst_progressiva import subst_progressiva
from subst_regressiva import subst_regressiva


def sherman_morrison(L, U, p, u, v, b):
    """Resolve (A + u v^T) x = b a partir de PA = LU, com
    O(n^2) flops (fórmula de Sherman-Morrison)."""
    # y e z resolvem A y = b e A z = u
    y = subst_regressiva(U, subst_progressiva(L, b[p]))
    z = subst_regressiva(U, subst_progressiva(L, u[p]))
    return y - z * (v @ y) / (1 + v @ z)
