import numpy as np


def elastic_brick(X, Y, nu):
    """Stiffness of elastic bricks with eight vertices,
    the X[e, k], with Young's modulus Y[e] and Poisson's
    ratio nu. Returns K_e = integral of B^T C B, with 8
    Gauss points, and C B at the center, which gives the
    stresses."""
    s = np.array([[i, j, k] for k in (-1, 1)
                  for j in (-1, 1) for i in (-1, 1)])
    C = np.diag([1 - nu] * 3 + [0.5 - nu] * 3)
    C[:3, :3] += nu * (1 - np.eye(3))
    C /= (1 + nu) * (1 - 2 * nu)         # with Y = 1
    K = np.zeros((len(X), 24, 24))
    for p in [*s / np.sqrt(3), np.zeros(3)]:
        q = 1 + s * p            # derivatives on the cube
        d = s * q[:, [1, 0, 0]] * q[:, [2, 2, 1]] / 8
        J = np.einsum("ki,ekj->eij", d, X)
        g = np.linalg.solve(J, np.array([d.T] * len(X)))
        B = np.zeros((len(X), 6, 24))
        for i in range(3):               # elongations
            B[:, i, i::3] = g[:, i]
            j = (i + 1) % 3              # shears
            B[:, 3 + i, i::3] = g[:, j]
            B[:, 3 + i, j::3] = g[:, i]
        S = Y[:, None, None] * (C @ B)
        if p.any():
            a = np.linalg.det(J)[:, None, None]
            K += a * (B.transpose(0, 2, 1) @ S)
    return K, S
