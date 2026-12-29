import numpy as np
import scipy.sparse as sp

# quadrature with 7 points, exact up to degree 5
_r = np.sqrt(15)
_a, _b = (6 - _r) / 21, (6 + _r) / 21
_L = np.array([[1/3, 1/3, 1/3]] + [np.roll([1 - 2*q, q, q], k)
               for q in (_a, _b) for k in range(3)])
_W = np.array([9/40] + [(155 - _r)/1200]*3 + [(155 + _r)/1200]*3)
_PAIRS = [(0, 1), (1, 2), (2, 0)]


def p2_points(P, T):
    """Adds the midpoints of the sides: returns the points
    X of the velocity and the six of each triangle."""
    E = np.sort(np.concatenate([T[:, p] for p in _PAIRS]), axis=1)
    E, i = np.unique(E, axis=0, return_inverse=True)
    X = np.concatenate([P, P[E].mean(axis=1)])
    return X, np.column_stack([T, len(P) + i.reshape(3, -1).T])


def _geometry(P, T):
    V = np.concatenate([np.ones((len(T), 3, 1)), P[T]], axis=2)
    g = np.linalg.inv(V)[:, 1:]         # gradients, 2 x 3
    return np.linalg.det(V) / 2, g


def _basis(g):
    """Values (point, function) and gradients of the P2 functions."""
    N = np.column_stack([_L * (2*_L - 1)] + [4*_L[:, i]*_L[:, j] for i, j in _PAIRS])
    D = [np.einsum("q,ed->eqd", 4*_L[:, i] - 1, g[:, :, i]) for i in range(3)]
    D += [4*(np.einsum("q,ed->eqd", _L[:, i], g[:, :, j]) + np.einsum("q,ed->eqd", _L[:, j], g[:, :, i])) for i, j in _PAIRS]
    return N, np.stack(D, axis=-1)  # e, q, direction, function


def _assemble(v, I, J, shape):
    i = np.repeat(I[:, :, None], J.shape[1], 2); j = np.repeat(J[:, None], I.shape[1], 1)
    return sp.csr_matrix((v.ravel(), (i.ravel(), j.ravel())), shape)


def stokes_p2p1(P, T, X, S):
    """Matrices of the P2-P1 element: L (gradients of one
    component of the velocity), B = -divergence, M and Mp
    (masses of the velocity, one component, and of the
    pressure)."""
    a, g = _geometry(P, T); N, D = _basis(g); n, m = len(X), len(P); w = np.outer(a, _W)
    L = _assemble(np.einsum("eq,eqdi,eqdj->eij", w, D, D), S, S, (n, n))
    M = _assemble(np.einsum("eq,qi,qj->eij", w, N, N), S, S, (n, n))
    Mp = _assemble(np.einsum("eq,qi,qj->eij", w, _L, _L), T, T, (m, m))
    B = [_assemble(-np.einsum("eq,qi,eqj->eij", w, _L, D[:, :, d]), T, S, (m, n)) for d in (0, 1)]
    return L, sp.csr_matrix(sp.hstack(B)), M, Mp


def p2_convection(P, T, S, u):
    """Convection matrices with the velocity u (n x 2): C, of
    (u.grad)v, one component, and G, of (v.grad)u, 2n x 2n."""
    a, g = _geometry(P, T); N, D = _basis(g); n = len(u); w = np.outer(a, _W); U = u[S]
    uq = np.einsum("qi,eid->eqd", N, U); du = np.einsum("eqdi,eic->eqcd", D, U)
    C = _assemble(np.einsum("eq,qi,eqd,eqdj->eij", w, N, uq, D), S, S, (n, n))
    G = [[_assemble(np.einsum("eq,qi,eq,qj->eij", w, N, du[:, :, c, d], N), S, S, (n, n)) for d in (0, 1)] for c in (0, 1)]
    return C, sp.csr_matrix(sp.bmat(G))
