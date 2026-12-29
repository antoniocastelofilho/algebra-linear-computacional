from forward_subst import forward_subst
from back_subst import back_subst


def sherman_morrison(L, U, p, u, v, b):
    """Solves (A + u v^T) x = b from PA = LU, in O(n^2)
    flops (Sherman-Morrison formula)."""
    # y and z solve A y = b and A z = u
    y = back_subst(U, forward_subst(L, b[p]))
    z = back_subst(U, forward_subst(L, u[p]))
    return y - z * (v @ y) / (1 + v @ z)
