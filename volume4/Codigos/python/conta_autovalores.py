import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as ssl


def conta_autovalores(A, s):
    """Número de autovalores de A, simétrica esparsa,
    menores que s: o de pivôs negativos de A - s I (lei da
    inércia). Usa P (A - s I) P^T = L U, sem mais trocas.
    """
    B = sp.csc_array(A - s * sp.eye_array(A.shape[0]))
    F = ssl.splu(B, permc_spec="MMD_AT_PLUS_A",
                 diag_pivot_thresh=0.0,
                 options=dict(SymmetricMode=True))
    if not np.array_equal(F.perm_r, F.perm_c):
        raise ValueError("houve trocas; mude s um pouco")
    return int(np.sum(F.U.diagonal() < 0))
