"""Tests of the codes and of the statements of Chapters 8 and 9 of Volume 3."""
import numpy as np
import scipy.sparse as sp
from iterative_methods import *
from chap8_9_examples import circular_wind, web, p95
nm = np.linalg.norm; g = np.random.default_rng(0)
# Example by hand, and LSQR exercise
A = np.array([[1., 0], [0, 1], [1, 1]]); b = np.array([1., 0, 0]); P = lambda x: A @ x; Q = lambda y: A.T @ y
assert np.allclose(cgls(P, Q, b, 0, 1)[0], [.5, 0]); assert np.allclose(cgls(P, Q, b, 0, 2)[0], [2/3, -1/3])
assert np.allclose(np.square(lsqr(P, Q, b, 0, 1)[1]), [1, .5]); assert np.isclose(lsqr(P, Q, b, 0, 2)[1][2]**2, 1/3)
def bidiag(A, b, k):
    m, n = A.shape; U = np.zeros((m, k+1)); V = np.zeros((n, k+1)); B = np.zeros((k+1, k+1)); U[:, 0] = b/nm(b)
    v = A.T @ U[:, 0]; B[0, 0] = nm(v); V[:, 0] = v/nm(v)
    for j in range(k):
        u = A @ V[:, j] - B[j, j]*U[:, j]; B[j+1, j] = nm(u); U[:, j+1] = u/nm(u)
        v = A.T @ U[:, j+1] - B[j+1, j]*V[:, j]; B[j+1, j+1] = nm(v); V[:, j+1] = v/nm(v)
    return U, V, B
assert np.allclose(bidiag(A, b, 1)[2], [[1, 0], [1, 1]])
A = g.standard_normal((40, 15)); b = g.standard_normal(40); U, s, Vt = np.linalg.svd(A, full_matrices=False); xq = np.linalg.lstsq(A, b, rcond=None)[0]
kap = s[0]/s[-1]; rh = b - A @ xq; prev = 0
for k in range(1, 9):
    x = cgls(P, Q, b, 0, k)[0]; y, h = lsqr(P, Q, b, 0, k); r = b - A @ x; assert np.allclose(x, y); assert np.isclose(h[-1], nm(r))
    assert nm(r - rh) <= 2*((kap-1)/(kap+1))**k*nm(b - rh); assert nm(x) > prev; prev = nm(x)
    Uk, Vk, B = bidiag(A, b, k); Bk = B[:, :k]; assert np.allclose(A @ Vk[:, :k], Uk @ Bk); assert np.allclose(Uk.T @ Uk, np.eye(k+1), atol=1e-8)
    th = np.linalg.svd(Bk, compute_uv=False); f = 1 - np.prod(1 - s[:, None]**2/th**2, axis=1)          # filters
    assert np.allclose(x, Vt.T @ (f/s*(U.T @ b)))
    t = nm(b)*np.eye(k+1)[0] - Bk @ np.linalg.lstsq(Bk, nm(b)*np.eye(k+1)[0], rcond=None)[0]; assert np.isclose(nm(A.T @ r), B[k, k]*abs(t[-1]))
    E = -np.outer(r, r @ A)/(r @ r); assert np.allclose(np.linalg.lstsq(A + E, b, rcond=None)[0], x); assert np.isclose(nm(E, 2), nm(A.T @ r)/nm(r))
    M = .3; z = Vk[:, :k] @ np.linalg.solve(Bk.T @ Bk + M*M*np.eye(k), Bk.T @ (nm(b)*np.eye(k+1)[0]))   # hybrid
    J = np.vstack([A, M*np.eye(15)]) @ Vk[:, :k]; assert np.allclose(z, Vk[:, :k] @ np.linalg.lstsq(J, np.r_[b, np.zeros(15)], rcond=None)[0])
assert np.allclose(lsqr(P, Q, b, 1e-13, 60)[0], xq)
C = A.T; d = g.standard_normal(15); assert np.allclose(cgls(lambda x: C @ x, lambda y: C.T @ y, d, 1e-13, 60)[0], np.linalg.pinv(C) @ d)  # minimum norm
w = 1/s[0]**2; assert np.allclose(landweber(P, Q, b, w, 7), Vt.T @ ((1 - (1 - w*s**2)**7)/s*(U.T @ b)))
R = np.linalg.qr(A[:25], mode="r"); assert np.isclose(np.linalg.cond(A @ np.linalg.inv(R)), np.linalg.cond(np.linalg.qr(A)[0][:25]))    # sample
xb = g.standard_normal(15); e = .3*g.standard_normal(40); bb = A @ xb + e; x = 0*xb                    # descent until the discrepancy
while nm(bb - A @ x) > 2*nm(e): z = x + w*A.T @ (bb - A @ x); assert nm(xb - z) < nm(xb - x); x = z
N = np.block([[np.eye(40), A], [A.T, np.zeros((15, 15))]]); ev = np.sort(np.r_[.5 + np.sqrt(.25+s**2), .5 - np.sqrt(.25+s**2), np.ones(25)]); assert np.allclose(np.linalg.eigvalsh(N), ev)
# Chapter 9: heat
n = 6; h = 1/(n+1); A = poisson3d(n)/h**2; Ad = A.toarray(); u = g.random(n**3); d = 1 + .02*A.diagonal()
z = u
for _ in range(3): z = np.linalg.solve(np.eye(n**3) + .02*Ad, z)
v, k = heat(A, u, .02, 3, lambda r: r/d, 1e-10); assert nm(v - z) < 1e-8 and k > 0; assert z.min() >= 0 and z.max() <= u.max()
ev = np.linalg.eigvalsh(np.eye(n**3) + .02*Ad); assert ev[-1]/ev[0] < 1 + 12*.02/h**2
l = 12*32**2*np.sin(np.pi/64)**2; assert abs(((1-.005*l)/(1+.005*l))**10*np.exp(3*np.pi**2*.1) - 1) < .025    # Crank-Nicolson
# convection: upwind M-matrix, or with Pe < 1
for eps, c in ((1e-3, True), (.2, False), (.2, True)):
    B = circular_wind(8, eps, c).toarray(); I = np.linalg.inv(B); assert I.min() > -1e-12; assert (B - np.diag(np.diag(B))).max() <= 1e-15; assert B.sum(1).min() > -1e-14
# tomography: the sum of the row is the chord of the ray in the square; constant image
T = tomography(20, [0, np.pi/4], 31); q = np.asarray(T.sum(1)).ravel(); assert abs(q[:31] - 20).max() < .6; assert abs(q[31+15] - 20*np.sqrt(2)) < .6
assert T.shape == (62, 400) and T.data.min() > 0
# PageRank: compares with the eigenvector of G, and Jacobi with Gauss-Seidel
n = 200; P = web(n, g); P.setdiag(0); P.eliminate_zeros(); s = np.asarray(P.sum(0)).ravel(); P = sp.csr_matrix(P @ sp.diags(np.where(s > 0, 1/np.where(s > 0, s, 1), 0)))
D = P.toarray(); a = D.sum(0) == 0; G = .85*(D + np.outer(np.ones(n)/n, a)) + .15/n; x = np.ones(n)/n
for _ in range(300): x = G @ x
assert abs(pagerank_gs(P, .85, 1e-13, 500)[0] - x).sum() < 1e-11
one = np.ones(n); y = np.linalg.solve(np.eye(n) - .85*D, one); yj = yg = one; L = np.eye(n) - .85*np.tril(D)
for k in range(1, 30):
    yj = one + .85*D @ yj; yg = yg + np.linalg.solve(L, one - yg + .85*D @ yg)
    assert (yj <= yg + 1e-12).all() and (yg <= y + 1e-12).all() and abs(y - yj).sum() <= .85**k*abs(y - one).sum() + 1e-10
# extreme cases of LSQR, Kaczmarz with omega, and PageRank without convergence
I4 = np.eye(4); e = I4[0]; F = np.eye(4)[:, :2]
for M, c, sol in ((I4, e, e), (I4, 0*e, 0*e), (F, I4[3], np.zeros(2)), (3*I4, e, e/3)):
    x, h = lsqr(lambda z: M @ z, lambda z: M.T @ z, c, 1e-10, 9); assert np.allclose(x, sol) and np.isclose(h[-1], nm(c - M @ x))
assert np.allclose(kaczmarz(2*I4, 2*e, 0*e, range(4), .2), .2*e)
x, k = pagerank_gs(P, .85, 1e-13, 3); assert k == 3
print("ok")
