import numpy as np


def newton_picard(residual, matrix, solve, x, m, tol):
    """Solves R(x) = 0 by the corrections x - J^{-1} R(x).
    The first m steps use J = matrix(x, False), of Picard;
    the others, J = matrix(x, True), of Newton.
    solve(J, r) solves the linear system. Returns x and
    the norms of R.
    """
    r = residual(x)
    norms = [np.linalg.norm(r)]
    while norms[-1] > tol*norms[0] and len(norms) < 30:
        J = matrix(x, len(norms) > m)
        x = x - solve(J, r)
        r = residual(x)
        norms.append(np.linalg.norm(r))
    return x, norms
