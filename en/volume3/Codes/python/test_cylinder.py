"""Tests of the codes of the flow around the cylinder (Section 9.7)."""
import numpy as np
import scipy.sparse as sp
from iterative_methods import *
from cylinder_volume3 import Channel, navier, direct, precs, iterate
g = np.random.default_rng(0); c = Channel(6); P, T, X, S = c.P, c.T, c.X, c.S; one = np.ones(c.n); x, y = X.T
# mesh: positive areas, polygon with 24 sides removed from the channel
a = [np.linalg.det(np.column_stack([np.ones(3), P[t]]))/2 for t in T]; assert min(a) > 0
q = P - .2; v = np.flatnonzero(np.hypot(*q.T) < .0501); v = v[np.argsort(np.arctan2(q[v, 1], q[v, 0]))]; e = np.roll(v, -1)
assert len(v) == 24 and np.isclose(sum(a), 2.2*.41 - (q[v, 0]*q[e, 1] - q[v, 1]*q[e, 0]).sum()/2)
# exact integrals of polynomials
assert np.isclose(one @ c.M @ one, sum(a)) and np.isclose(c.Mp.sum(), sum(a)) and abs(c.L @ one).max() < 1e-12
f = x**2 - x*y; assert np.isclose(f @ c.L @ x, one @ c.M @ (2*x-y)) and np.isclose((c.B @ np.r_[f, y**2]).sum(), -one @ c.M @ (2*x+y))
# convection: C w = (u.grad) w and G w = (w.grad) u, and R is quadratic
u = np.column_stack([x+y, x-y]); C, G = p2_convection(P, T, S, u); assert np.isclose(one @ C @ (x*y), one @ c.M @ ((x+y)*y + (x-y)*x))
w = np.r_[y, x]; assert np.isclose(np.r_[one, 0*one] @ G @ w, one @ c.M @ (y+x)) and np.isclose(np.r_[0*one, one] @ G @ w, one @ c.M @ (y-x))
z = direct(*c.system(*c.block())[1:]); d = g.standard_normal(len(z))*1e-3; J = c.system(*c.block(c.full(z)[0], True))[1]
q = [c.residual(z+t*d) - c.residual(z) - t*(J @ d) for t in (1, 2)]; assert np.allclose(q[1], 4*q[0], rtol=1e-6, atol=1e-13)
# reactions: the total force on the boundary of a linear field without pressure is zero
assert abs((c.L @ x).sum()) < 1e-12
# Propositions
w = np.linalg.eigvalsh(np.diag(c.Mp.diagonal()**-.5) @ c.Mp @ np.diag(c.Mp.diagonal()**-.5)); assert .5 - 1e-12 <= w[0] and w[-1] <= 2 + 1e-12
z, h = navier(c, 1e-12); r = np.array(h)/h[0]; assert len(h) <= 7 and r[3] < r[2]**2 and r[4] < r[3]**2
u, p = c.full(z); F, K, b = c.system(*c.block(u)); m = c.nl; Fd = np.linalg.inv(F.toarray()); B = c.Bl; SS = B @ Fd @ B.T.toarray()
for s in (1, -1):
    M = saddle_prec(lambda r: Fd @ r, lambda r: s*np.linalg.solve(SS, r), B); assert len(gmres(lambda v: K @ M(v), b, 0*b, 9, 1e-9)[1]) == 3
R = g.standard_normal((40, 40)); Q = R[:, :12]; N = np.linalg.qr(g.standard_normal((40, 40)))[0]; Bq = N[:, :12].T; Fq = N @ np.block([[np.diag(1+g.random(12)), .3*R[:12, 12:]], [np.zeros((28, 12)), 2*np.eye(28)]]) @ N.T
v = g.standard_normal(12); assert np.allclose(schur_lsc(sp.csr_matrix(Fq), sp.csr_matrix(Bq), np.ones(40))(v), np.linalg.solve(Bq @ np.linalg.solve(Fq, Bq.T), v))
# solution and reference
c = Channel(12); z, h = navier(c); cd, cl = c.forces(*c.full(z)); assert abs(cd-5.57954) < .015 and abs(cl-.010619) < 1e-3
F, K, b = c.system(*c.block(c.full(z)[0])); y, k = iterate(c, K, b, precs(c, c.full(z)[0], F, "LSC", "RS"), 1e-9); assert np.allclose(y, z, rtol=1e-5, atol=1e-6), k
print("ok")
