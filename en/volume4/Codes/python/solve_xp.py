import numpy as np
import scipy.linalg


def solve_xp(A, b):
    """Solves A x = b by LU wherever A is: on the
    processor (NumPy) or on the card (CuPy). The answer
    stays in the same place as A.
    """
    if isinstance(A, np.ndarray):
        la = scipy.linalg
    else:                            # A is a CuPy array
        import cupyx.scipy.linalg as la
    factor = la.lu_factor(A)
    x = la.lu_solve(factor, b)
    r = b - A @ x                    # one correction
    return x + la.lu_solve(factor, r)
