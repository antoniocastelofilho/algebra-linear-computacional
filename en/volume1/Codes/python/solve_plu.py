from lu_pivot import lu_pivot
from forward_subst import forward_subst
from back_subst import back_subst


def solve_plu(A, b):
    """Solves A x = b by PA = LU with partial pivoting."""
    L, U, p = lu_pivot(A)
    y = forward_subst(L, b[p])       # L y = P b
    return back_subst(U, y)        # U x = y
