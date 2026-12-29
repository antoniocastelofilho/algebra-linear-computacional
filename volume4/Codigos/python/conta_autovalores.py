import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as ssl


def conta_autovalores(A, tau):
    """Número de autovalores de A, simétrica esparsa,
    menores que tau: o de pivôs negativos de A - tau I
    (lei da inércia). Usa P (A - tau I) P^T = L U, sem
    mais trocas.
    """
    I = sp.eye_array(A.shape[0])
    B = sp.csc_array(A - tau * I)
    F = ssl.splu(B, permc_spec="MMD_AT_PLUS_A",
                 diag_pivot_thresh=0.0,
                 options=dict(SymmetricMode=True))
    if not np.array_equal(F.perm_r, F.perm_c):
        raise ValueError("houve trocas; mude tau")
    return int(np.sum(F.U.diagonal() < 0))
