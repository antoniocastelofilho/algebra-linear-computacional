import numpy as np
import scipy.sparse as sp


def malha_3d(n, L=16., rocha=70.):
    """Malha de hexaedros de um trecho de comprimento L da
    barragem de Koyna, sobre um bloco de rocha. O lado dos
    elementos na base é 70/n metros. Devolve os pontos P,
    os hexaedros H e a marca dos que são de rocha.
    """
    h = 70/n
    k = round(rocha/h)
    x = h*np.arange(-k, n + k + 1)
    y = np.linspace(0, L, max(round(L/h), 1) + 1)
    z = np.concatenate([h*np.arange(-k, 0),
        np.linspace(0, 66.5, round(66.5/h) + 1),
        np.linspace(66.5, 103, round(36.5/h) + 1)[1:]])
    nx, ny, nz = len(x), len(y), len(z)
    q = np.arange(nx*ny*nz).reshape(nz, ny, nx)
    c = [q[k:nz - 1 + k, j:ny - 1 + j, i:nx - 1 + i].ravel()
         for k in (0, 1) for j in (0, 1) for i in (0, 1)]
    H = np.column_stack(c)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    m = P[H].mean(1)
    H = H[(m[:, 2] < 0) | ((m[:, 0] > 0) & (m[:, 0] < 70))]
    usados, H = np.unique(H, return_inverse=True)
    P, H = P[usados], H.reshape(-1, 8)
    b = np.interp(P[:, 2], [0, 66.5, 103], [70, 19.25, 14.8])
    P[P[:, 2] > 0, 0] *= b[P[:, 2] > 0]/70
    return P, H, P[H][:, :, 2].mean(1) < 0
