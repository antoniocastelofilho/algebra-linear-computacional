import numpy as np
from rot_givens import rot_givens


def rank1_diag(d, z, rho):
    """Eigenvalues and eigenvectors of
    diag(d) + rho z z^T."""
    if rho < 0:
        lam, V = rank1_diag(-d, z, -rho)
        return -lam, V
    eps, n = np.finfo(float).eps, len(d)
    i = np.argsort(d)
    d, z, V = d[i], z[i], np.eye(n)[:, i]
    # deflation: z[k] negligible or d[k] close to d[u]
    nz = np.linalg.norm(z)
    tol = 8*eps*max(max(abs(d)), rho*nz**2)
    u = -1
    for k in range(n):
        if rho*abs(z[k])*nz <= tol:
            z[k] = 0
            continue
        if u >= 0 and d[k] - d[u] <= tol:
            c, s = rot_givens(z[k], z[u])
            z[k], z[u] = c*z[k] + s*z[u], 0
            G = np.array([[c, s], [-s, c]])
            V[:, [k, u]] = V[:, [k, u]] @ G.T
        u = k
    a = np.flatnonzero(z)
    m, lam = len(a), d.copy()
    if m == 0:
        return lam, V
    # secular equation: root j = o + x, with the closest
    # pole at the origin o; Dif[i,j] = D[i] - lam[j]
    D, z2 = d[a], z[a]**2
    Dif = np.zeros((m, m))
    end = np.append(D[1:], D[-1] + rho*sum(z2))
    for j in range(m):
        o, h = D[j], (end[j] - D[j])/2
        x1, x2 = 0, h if j < m-1 else 2*h
        if j < m-1 and 1 + rho*sum(z2/(D - o - h)) < 0:
            o, x1, x2 = end[j], -h, 0
        while True:
            x = (x1 + x2)/2
            if x <= x1 or x >= x2:
                break
            if 1 + rho*sum(z2/(D - o - x)) < 0:
                x1 = x
            else:
                x2 = x
        x = x1 if x1 != 0 else x2
        Dif[:, j] = (D - o) - x
        lam[a[j]] = o + x
    # Loewner vector and eigenvectors
    W = np.zeros((m, m))
    for i in range(m):
        k = np.arange(m) != i
        q = np.prod(Dif[i, k] / (D[i] - D[k]))
        zi = np.sqrt(-Dif[i, i]*q/rho)
        W[i, :] = np.copysign(zi, z[a[i]]) / Dif[i, :]
    V[:, a] = V[:, a] @ (W / np.linalg.norm(W, axis=0))
    return lam, V
