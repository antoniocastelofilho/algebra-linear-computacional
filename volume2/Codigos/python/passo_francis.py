import numpy as np
from householder import householder
from semel_hous import semel_hous


def passo_francis(H, Q, p, q, s, t):
    """Passo duplo implícito no bloco de índices p a q, q
    >= p+2; s e t: soma e produto das duas
    translações."""
    H, Q = H.copy(), Q.copy()
    x = np.array([
        H[p, p]*(H[p, p] - s) + t + H[p, p+1]*H[p+1, p],
        H[p+1, p]*(H[p, p] + H[p+1, p+1] - s),
        H[p+1, p]*H[p+2, p+1]])
    for k in range(p, q):
        i = slice(k, min(k+3, q+1))
        v, _ = householder(x)
        semel_hous(H, Q, v, i, max(k-1, 0), min(k+4, q+1))
        if k > p:
            H[k+1:i.stop, k-1] = 0
        # a saliência seguinte
        x = H[k+1:min(k+4, q+1), k].copy()
    return H, Q
