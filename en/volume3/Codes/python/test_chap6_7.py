"""Tests the codes and the results of Chapters 6 and 7."""
import numpy as np
import scipy.sparse as sp
from iterative_methods import *
nm = np.linalg.norm
lin = lambda n: sp.csr_matrix(sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n)))
# interpolation, Galerkin in one dimension, example by hand
P = interpolate(3, 1).toarray()
assert np.allclose(2*P.T, [[1, 2, 1, 0, 0, 0, 0], [0, 0, 1, 2, 1, 0, 0], [0, 0, 0, 0, 1, 2, 1]])
assert np.allclose(P.T @ lin(7) @ P, lin(3).toarray()/2)
A = lin(3); P = interpolate(1, 1); b = np.array([1., 0, 1]); x = correct(A.toarray(), 0*b, b, P.toarray(), P.toarray())
x = x[0] if isinstance(x, tuple) else x
assert np.allclose(x, [.5, 1, .5]); x = x + (b - A @ x)/3; assert np.allclose(x, [5/6, 2/3, 5/6])
# two grids: spectral radius
for n in (7, 31):
    T = lin(n).toarray(); P = interpolate((n-1)//2, 1).toarray(); C = np.eye(n) - P @ np.linalg.solve(P.T @ T @ P, P.T @ T)
    for om, res in ((2/3, (1/3, 1/9)), (1/2, (1/2, 1/4, 1/8))):
        for nu, val in enumerate(res, 1):
            E = C @ np.linalg.matrix_power(np.eye(n) - om/2*T, nu); assert np.isclose(max(abs(np.linalg.eigvals(E))), val)
# line smoother (exercise): factors of the high frequencies
n = 15; j = np.arange(1, n+1); u = 1 - np.cos(j*np.pi/(n+1))
for e in (1, .1, .001):
    t = (e*u[:, None] + u)/(e + u); high = (j[:, None] >= 8) | (j >= 8); assert abs(1 - 2/3*t)[high].max() <= 2/3
g = np.random.default_rng(1)
def matrix(H, A, om):
    N = A.shape[0]; return np.column_stack([cycle(H, c, 0*c, 1, 1, om) for c in np.eye(N)])
# M-matrices with random coefficients: coarse points, interpolation, two-grid bound, symmetric V-cycle
for k in range(3):
    m = 8; N = m*m; id = np.arange(N).reshape(m, m); W = np.zeros((N, N))
    for p, q in ((id[1:].ravel(), id[:-1].ravel()), (id[:, 1:].ravel(), id[:, :-1].ravel())):
        W[p, q] = 10**g.uniform(-3, 3, len(p))
    W = W + W.T; A = sp.csr_matrix(np.diag(W.sum(1) + 10**g.uniform(-3, 0, N)) - W); Ad = A.toarray(); d = A.diagonal()
    S = strong(A, .25); P = interp_rs(A).toarray(); c = np.flatnonzero((P == 1).sum(1) & ((P != 0).sum(1) == 1) & (P.max(1) == 1))
    nc = P.shape[1]; gr = np.array([np.flatnonzero((P[:, j] == 1) & ((P != 0).sum(1) == 1))[0] for j in range(nc)])
    f = np.setdiff1d(np.arange(N), gr); beta = max(W[i].sum()/W[i, gr][P[i] != 0].sum() for i in f)
    for _ in range(20):                    # approximation property
        e = g.standard_normal(N); r = e - P @ e[gr]; assert d @ r**2 <= beta*(e @ Ad @ e)*(1+1e-10)
    C = np.eye(N) - P @ np.linalg.solve(P.T @ Ad @ P, P.T @ Ad); E = (np.eye(N) - .5*Ad/d[:, None]) @ C
    G = np.linalg.cholesky(Ad).T; nA = nm(G @ E @ np.linalg.inv(G), 2); assert nA <= np.sqrt(1 - 1/(2*beta)) + 1e-10
    print(f"beta={beta:.2f} ||E||_A={nA:.3f} bound={np.sqrt(1-1/(2*beta)):.3f}")
    for f_ in (interp_rs, interp_sa):
        H = hierarchy(A, f_, 6); B = matrix(H, A, .6); assert np.allclose(B, B.T, atol=1e-8*abs(B).max())
        ev = np.sort(np.linalg.eigvals(B @ Ad).real); assert ev[0] > 0 and ev[-1] <= 1 + 1e-6
# aggregates of three points in one dimension
P = interp_sa(lin(9)).toarray(); print(np.round(3*P.T, 3))
assert set(aggregate(strong(poisson3d(6), .25))) == set(range(interp_sa(poisson3d(6)).shape[1]))
# full multigrid: without cycles, the interpolation of the coarse solution; with many, the solution
A = poisson3d(7); b = np.random.default_rng(1).standard_normal(343); H = hierarchy(A, lambda B: interpolate((round(B.shape[0]**(1/3)) - 1)//2, 3), 30)
P = H[0][1]; y = np.linalg.solve((P.T @ A @ P).toarray(), P.T @ b)
assert len(H) == 2 and np.allclose(full_multigrid(H, b, 0, 1, 6/7), P @ y) and nm(b - A @ full_multigrid(H, b, 60, 1, 6/7)) < 1e-9
# the levels stop when the grid does not shrink: diagonal matrix, or isolated points
for f in (interp_rs, interp_sa):
    assert len(hierarchy(sp.csr_matrix(sp.identity(50)*2.), f, 10)) == 1
    A = sp.csr_matrix(sp.block_diag([poisson3d(4), sp.identity(40)])); H = hierarchy(A, f, 10); b = np.ones(104)
    x = pcg(lambda z: A @ z, lambda r: cycle(H, r, 0*r, 1, 1, 2/3), b, 0*b, 1e-10, 60)[0]; assert nm(b - A @ x) < 1e-8
print("ok")
