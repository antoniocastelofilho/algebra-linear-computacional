from lu_pivo import lu_pivo
from subst_progressiva import subst_progressiva
from subst_regressiva import subst_regressiva


def refinamento(A, b, passos):
    """Resolve A x = b por PA = LU e aplica o número dado
    de passos de refinamento, reaproveitando L, U e p."""
    L, U, p = lu_pivo(A)
    x = subst_regressiva(U, subst_progressiva(L, b[p]))
    for _ in range(passos):
        r = b - A @ x                    # resíduo
        y = subst_progressiva(L, r[p])
        d = subst_regressiva(U, y)       # A d = r
        x = x + d
    return x
