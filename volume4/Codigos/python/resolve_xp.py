import numpy as np
import scipy.linalg


def resolve_xp(A, b):
    """Resolve A x = b por LU onde A estiver: no
    processador (NumPy) ou na placa (CuPy). A resposta
    fica no mesmo lugar que A.
    """
    if isinstance(A, np.ndarray):
        la = scipy.linalg
    else:                            # A é matriz da CuPy
        import cupyx.scipy.linalg as la
    fator = la.lu_factor(A)
    x = la.lu_solve(fator, b)
    r = b - A @ x                    # uma correção
    return x + la.lu_solve(fator, r)
