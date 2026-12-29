import numpy as np


def qr_translacao(H, tipo):
    """Um passo QR com translação tau. tipo: 0 sem
    translação, 1 Rayleigh, 2 Wilkinson."""
    n = len(H)
    tau = 0
    if tipo == 1:
        tau = H[-1, -1]
    elif tipo == 2:
        e = np.linalg.eigvals(H[-2:, -2:])
        tau = e[np.argmin(abs(e - H[-1, -1]))]
    Q, R = np.linalg.qr(H - tau*np.eye(n))
    return R @ Q + tau*np.eye(n)
