from lu_pivot import lu_pivot
from forward_subst import forward_subst
from back_subst import back_subst


def refinement(A, b, steps):
    """Solves A x = b by PA = LU and applies the given
    number of steps of refinement, reusing L, U, and p."""
    L, U, p = lu_pivot(A)
    x = back_subst(U, forward_subst(L, b[p]))
    for _ in range(steps):
        r = b - A @ x                    # residual
        y = forward_subst(L, r[p])
        d = back_subst(U, y)       # A d = r
        x = x + d
    return x
