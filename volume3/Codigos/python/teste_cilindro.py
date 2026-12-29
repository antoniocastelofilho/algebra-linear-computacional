"""Testes dos códigos do escoamento em torno do cilindro (Seção 9.7)."""
import numpy as np
import scipy.sparse as sp
from metodos_iterativos import *
from cilindro_volume3 import Canal, navier, direto, precs, itera
g = np.random.default_rng(0); c = Canal(6); P, T, X, S = c.P, c.T, c.X, c.S; um = np.ones(c.n); x, y = X.T
# malha: áreas positivas, polígono de 24 lados tirado do canal
a = [np.linalg.det(np.column_stack([np.ones(3), P[t]]))/2 for t in T]; assert min(a) > 0
q = P - .2; v = np.flatnonzero(np.hypot(*q.T) < .0501); v = v[np.argsort(np.arctan2(q[v, 1], q[v, 0]))]; e = np.roll(v, -1)
assert len(v) == 24 and np.isclose(sum(a), 2.2*.41 - (q[v, 0]*q[e, 1] - q[v, 1]*q[e, 0]).sum()/2)
# integrais exatas de polinômios
assert np.isclose(um @ c.M @ um, sum(a)) and np.isclose(c.Mp.sum(), sum(a)) and abs(c.L @ um).max() < 1e-12
f = x**2 - x*y; assert np.isclose(f @ c.L @ x, um @ c.M @ (2*x-y)) and np.isclose((c.B @ np.r_[f, y**2]).sum(), -um @ c.M @ (2*x+y))
# convecção: C w = (u.grad) w e G w = (w.grad) u, e R é quadrático
u = np.column_stack([x+y, x-y]); C, G = conveccao_p2(P, T, S, u); assert np.isclose(um @ C @ (x*y), um @ c.M @ ((x+y)*y + (x-y)*x))
w = np.r_[y, x]; assert np.isclose(np.r_[um, 0*um] @ G @ w, um @ c.M @ (y+x)) and np.isclose(np.r_[0*um, um] @ G @ w, um @ c.M @ (y-x))
z = direto(*c.sistema(*c.bloco())[1:]); d = g.standard_normal(len(z))*1e-3; J = c.sistema(*c.bloco(c.completa(z)[0], True))[1]
q = [c.residuo(z+t*d) - c.residuo(z) - t*(J @ d) for t in (1, 2)]; assert np.allclose(q[1], 4*q[0], rtol=1e-6, atol=1e-13)
# reações: a força total sobre a fronteira de um campo linear sem pressão é nula
assert abs((c.L @ x).sum()) < 1e-12
# Proposições
w = np.linalg.eigvalsh(np.diag(c.Mp.diagonal()**-.5) @ c.Mp @ np.diag(c.Mp.diagonal()**-.5)); assert .5 - 1e-12 <= w[0] and w[-1] <= 2 + 1e-12
z, h = navier(c, 1e-12); r = np.array(h)/h[0]; assert len(h) <= 7 and r[3] < r[2]**2 and r[4] < r[3]**2
u, p = c.completa(z); F, K, b = c.sistema(*c.bloco(u)); m = c.nl; Fd = np.linalg.inv(F.toarray()); B = c.Bl; SS = B @ Fd @ B.T.toarray()
for s in (1, -1):
    M = prec_sela(lambda r: Fd @ r, lambda r: s*np.linalg.solve(SS, r), B); assert len(gmres(lambda v: K @ M(v), b, 0*b, 9, 1e-9)[1]) == 3
R = g.standard_normal((40, 40)); Q = R[:, :12]; N = np.linalg.qr(g.standard_normal((40, 40)))[0]; Bq = N[:, :12].T; Fq = N @ np.block([[np.diag(1+g.random(12)), .3*R[:12, 12:]], [np.zeros((28, 12)), 2*np.eye(28)]]) @ N.T
v = g.standard_normal(12); assert np.allclose(schur_lsc(sp.csr_matrix(Fq), sp.csr_matrix(Bq), np.ones(40))(v), np.linalg.solve(Bq @ np.linalg.solve(Fq, Bq.T), v))
# solução e referência
c = Canal(12); z, h = navier(c); cd, cl = c.forcas(*c.completa(z)); assert abs(cd-5.57954) < .015 and abs(cl-.010619) < 1e-3
F, K, b = c.sistema(*c.bloco(c.completa(z)[0])); y, k = itera(c, K, b, precs(c, c.completa(z)[0], F, "LSC", "RS"), 1e-9); assert np.allclose(y, z, rtol=1e-5, atol=1e-6), k
print("ok")
