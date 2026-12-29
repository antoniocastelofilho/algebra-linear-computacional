import numpy as np


def shifted_qr(H, kind):
    """One QR step with shift tau. kind: 0 no shift,
    1 Rayleigh, 2 Wilkinson."""
    n = len(H)
    tau = 0
    if kind == 1:
        tau = H[-1, -1]
    elif kind == 2:
        e = np.linalg.eigvals(H[-2:, -2:])
        tau = e[np.argmin(abs(e - H[-1, -1]))]
    Q, R = np.linalg.qr(H - tau*np.eye(n))
    return R @ Q + tau*np.eye(n)
