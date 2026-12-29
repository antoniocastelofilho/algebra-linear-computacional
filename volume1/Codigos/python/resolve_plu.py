from lu_pivo import lu_pivo
from subst_progressiva import subst_progressiva
from subst_regressiva import subst_regressiva


def resolve_plu(A, b):
    """Resolve A x = b por PA = LU com pivoteamento
    parcial."""
    L, U, p = lu_pivo(A)
    y = subst_progressiva(L, b[p])       # L y = P b
    return subst_regressiva(U, y)        # U x = y
