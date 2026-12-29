"""Testa os códigos e os resultados dos capítulos 4 e 5."""
import numpy as np
from metodos_iterativos import *
nm = np.linalg.norm
g = np.random.default_rng(4)
n = 40
A = 4*np.eye(n) + g.standard_normal((n, n))/3
b = g.standard_normal(n); P = lambda z: A @ z; z0 = np.zeros(n)
# GMRES: mínimo resíduo no espaço de Krylov, e norma obtida pelas rotações
V = np.column_stack([np.linalg.matrix_power(A, j) @ b for j in range(6)])
y = np.linalg.lstsq(A @ V, b, rcond=None)[0]
x, h = gmres(P, b, z0, 6, 0)
assert np.allclose(x, V @ y) and np.isclose(h[-1], nm(b - A @ x))
x, h = gmres(P, b, z0, n, 1e-12); assert nm(b - A @ x) < 1e-10
# término em k passos (polinômio mínimo) e matriz companheira
C = np.zeros((8, 8)); C[1:, :-1] = np.eye(7); C[:, -1] = -np.poly(1 + .1*np.arange(8))[:0:-1]
assert np.allclose(np.sort(np.linalg.eigvals(C).real), 1 + .1*np.arange(8), atol=1e-3)
e = np.eye(8)[0]
x, h = gmres(lambda z: C @ z, e, 0*e, 8, 1e-8)
assert np.allclose(h[:8], 1) and nm(e - C @ x) < 1e-6
# parte simétrica
mu = np.linalg.eigvalsh((A+A.T)/2)[0]; s = nm(A, 2); assert mu > 0
r = b - P(gmres(P, b, z0, 1, 0)[0]); assert nm(r)**2 <= (1-mu**2/s**2)*nm(b)**2
# MINRES = GMRES para A simétrica
S = (A + A.T)/2 - 4*np.eye(n)
for k in (1, 2, 3, 7, 15):
    xg, h = gmres(lambda z: S @ z, b, z0, k, 0)
    xm = minres(lambda z: S @ z, b, 0, k)[0]
    assert np.allclose(xg, xm)
x, k = minres(lambda z: S @ z, b, 1e-10, 500); assert nm(b - S @ x) < 1e-8*nm(b), k
x, k = bicgstab(P, b, z0, 1e-10, 500); assert nm(b - A @ x) < 1e-8
# exemplo à mão, GMRES 2x2
A2 = np.array([[1., 1], [-1, 1]]); b2 = np.array([1., 0])
x, h = gmres(lambda z: A2 @ z, b2, 0*b2, 1, 0); assert np.allclose(x, [.5, 0]) and np.isclose(h[1], 2**-.5)
# precondicionados
K = poisson3d(5).toarray(); N = 125; b = g.standard_normal(N); h = 1/6
D, L = np.diag(np.diag(K)), np.tril(K, -1)
mu = 2*np.sin(np.pi*h/2)**2; tau = min(1, 2*np.sqrt(mu)); w = 2 - tau
M = w/(2-w)*(D/w+L) @ np.linalg.inv(D) @ (D/w+L).T
ev = np.sort(np.linalg.eigvals(np.linalg.solve(M, K)).real)
assert ev[-1] <= 1+1e-10 and 1/ev[0] <= 1/tau + tau/(4*w*mu) + 1e-9
assert np.allclose(M, (K + (2-w)**2/(4*w)*D + w*(L @ np.linalg.inv(D) @ L.T - D/4))/(2-w))
G = cholinc(K); Mi = G @ G.T
assert np.allclose(Mi[K != 0], K[K != 0])
# sem triângulos: só a diagonal muda
d = np.zeros(N)
for i in range(N): d[i] = K[i, i] - sum(K[i, j]**2/d[j] for j in np.flatnonzero(K[i, :i]))
assert np.allclose(Mi, (np.diag(d)+L) @ np.diag(1/d) @ (np.diag(d)+L).T)
R = lambda r: np.linalg.solve(Mi, r)
x, k1 = gradprec(lambda z: K @ z, R, b, 0*b, 1e-10, 500); assert nm(b - K @ x) < 1e-8
G1 = np.linalg.cholesky(Mi); Ki = np.linalg.solve(G1, np.linalg.solve(G1, K).T)
y = gradconj(lambda z: Ki @ z, np.linalg.solve(G1, b), 0*b, 0, 5)[0]
assert np.allclose(np.linalg.solve(G1.T, y), gradprec(lambda z: K @ z, R, b, 0*b, 0, 5)[0])
idx = np.arange(N).reshape(5, 25); T = schwarz(K, [np.r_[idx[0], idx[1]], np.r_[idx[1], idx[2], idx[3]], np.r_[idx[3], idx[4]]])
Mm = np.column_stack([T(c) for c in np.eye(N)]); assert np.allclose(Mm, Mm.T)
assert max(np.linalg.eigvals(Mm @ K).real) <= 2+1e-9
x, h = fgmres(lambda z: K @ z, lambda q, k: gradconj(lambda z: K @ z, q, 0*q, .1, 50)[0], b, 30, 1e-9)
assert nm(b - K @ x) < 1e-7
# M-matriz não simétrica etc: exemplo 4x4 à mão (Poisson 2x2)
Q = np.array([[4., -1, -1, 0], [-1, 4, 0, -1], [-1, 0, 4, -1], [0, -1, -1, 4]])
G = cholinc(Q); print(np.diag(G)**2, (G @ G.T - Q)[1, 2])
# casos extremos: solução no primeiro meio passo, b = 0, GMRES(m)
I3 = 3*np.eye(8); u = np.arange(1., 9)
x, k = bicgstab(lambda z: I3 @ z, u, 0*u, 1e-10, 9); assert k == 1 and np.allclose(x, u/3)
x, h = fgmres(lambda z: I3 @ z, lambda q, k: q, 0*u, 4, 1e-8); assert not x.any()
x, h = gmres_m(P, z0 + 1, z0, 5, 1e-10, 999); assert nm(z0 + 1 - A @ x) < 1e-8 and np.isclose(h[-1], nm(z0 + 1 - A @ x))
assert len(gmres_m(P, z0 + 1, z0, 5, 0, 12)[1]) <= 17
# MINRES precondicionado: igual ao MINRES em G^{-1} S G^{-T}, e K de sela com três autovalores
b = g.standard_normal(n); C = np.eye(n) + (V := g.standard_normal((n, n)))@V.T/n; G = np.linalg.cholesky(C)
St = np.linalg.solve(G, np.linalg.solve(G, S).T)
for k in (1, 2, 5, 11):
    y = minres(lambda z: St @ z, np.linalg.solve(G, b), 0, k)[0]
    assert np.allclose(np.linalg.solve(G.T, y), minres_prec(lambda z: S @ z, lambda r: np.linalg.solve(C, r), b, 0, k)[0])
assert minres_prec(lambda z: S @ z, lambda r: r, 0*b, 1e-8, 9)[1] == 0
B = g.standard_normal((12, n)); A1 = C; Se = B @ np.linalg.solve(A1, B.T); Kz = np.block([[A1, B.T], [B, np.zeros((12, 12))]])
Mz = np.block([[A1, 0*B.T], [0*B, Se]]); b = g.standard_normal(n + 12)
x, k = minres_prec(lambda z: Kz @ z, lambda r: np.linalg.solve(Mz, r), b, 1e-9, 50); assert k == 3 and nm(b - Kz @ x) < 1e-6
Mz[n:, n:] = np.eye(12); sg = np.linalg.eigvalsh(Se); ev = np.sort(np.linalg.eigvals(np.linalg.solve(Mz, Kz)).real)
assert np.allclose(ev, np.sort(np.r_[np.ones(n-12), .5 + np.sqrt(.25 + sg), .5 - np.sqrt(.25 + sg)]))
print("ok")
