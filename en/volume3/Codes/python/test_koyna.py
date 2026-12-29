"""Tests of the codes of the dam in 3D (Section 9.6)."""
import numpy as np
from iterative_methods import *
from koyna_volume3 import problem, solution, YC, NU, WEIGHT
g = np.random.default_rng(0)
# slanted brick: rank 18, rigid motions in the null space, exact stress in a linear field
s = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], float); X = s @ (np.eye(3) + .3*g.random((3, 3))) + .05*g.random((8, 3))
K, S = elastic_brick(X[None], np.array([2.]), .15); K, S = K[0], S[0]; w = np.linalg.eigvalsh(K)
assert np.allclose(K, K.T) and np.sum(w > 1e-10*w[-1]) == 18 and np.allclose(K @ rigid_motions(X), 0)
G = g.random((3, 3)); e = (G+G.T)/2; mu = 2/2/1.15; la = 2*.15/(1.15*.7); t = la*np.trace(e)*np.eye(3) + 2*mu*e
assert np.allclose(S @ (X @ G.T).ravel(), t[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]])
# unit cube: energy of a simple elongation
K1 = elastic_brick(s[None], np.ones(1), 0.)[0][0]; u = np.zeros((8, 3)); u[:, 0] = s[:, 0]; assert np.isclose(u.ravel() @ K1 @ u.ravel(), 1)
# mesh and forces: weight, thrust, positivity
P, T, Y, A, f, l = problem(7); assert np.isclose(-f[1::3].sum()/1e5, 93.05, atol=.01) and np.isclose(f[0::3].sum()/1e5, 9.81*91.75**2/2/1000, rtol=2e-3)
K = assemble_bricks(P, T, Y, NU); V = rigid_motions(P); assert abs(K @ V).max() < 1e-9*YC and abs(A-A.T).max() < 1e-6
# Propositions: bound of Lambda, PR = V far from the supports, coarse matrix annihilates R
mu = max(np.linalg.eigvalsh(k/np.sqrt(np.outer(np.diag(k), np.diag(k))))[-1] for k in elastic_brick(P[T], Y, NU)[0]); assert mu < 5.9
d = A.diagonal(); x = g.random(len(d))
for _ in range(60): x = A @ x/d; x /= np.linalg.norm(x)
assert x @ (A @ x)/(x @ (d*x)) <= mu
Q, R = rigid_interp(A, V[l], 3); AV = A @ V[l]; free = abs(AV).max(1) < 1e-9*YC; assert free.mean() > .8 and np.allclose((Q @ R)[free], V[l][free])
Ac = Q.T @ A @ Q; om = np.linalg.lstsq((AV/d[:, None]).reshape(-1, 1), (V[l] - Q @ R).reshape(-1), rcond=None)[0][0]
assert np.allclose(Ac @ R, Q.T @ (AV - om*(A @ (AV/d[:, None]))), atol=1e-6*abs(Ac @ R).max())
# the cycle is symmetric and positive, and the solution is that of the direct method
H = rigid_hierarchy(A, V[l], 3, 400); c = lambda r: cycle(H, r, 0*r, 1, 1, 1/3); a, b = g.standard_normal((2, len(l)))
assert np.isclose(a @ c(b), b @ c(a)) and a @ c(a) > 0
from scipy.sparse.linalg import spsolve
x, k = pcg(lambda v: A @ v, c, f[l], 0*a, 1e-10, 200); assert k < 100 and np.allclose(x, spsolve(A.tocsc(), f[l]), rtol=1e-6, atol=1e-9)
print("ok")
