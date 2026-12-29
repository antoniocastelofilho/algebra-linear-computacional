import numpy as np


def prec_sela(resolve_f, resolve_s, B):
    """Precondicionador M = [F B'; 0 -S] do ponto de sela.
    resolve_f(r) = F^{-1} r e resolve_s(r) = S^{-1} r são
    exatos ou aproximados. Devolve a função r -> M^{-1} r.
    """
    n = B.shape[1]

    def resolve(r):
        p = -resolve_s(r[n:])
        u = resolve_f(r[:n] - B.T @ p)
        return np.concatenate([u, p])

    return resolve
