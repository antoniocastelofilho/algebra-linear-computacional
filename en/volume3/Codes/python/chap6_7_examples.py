"""Recomputes the numbers of Chapters 6 and 7 of Volume 3.
Usage: python3 chap6_7_examples.py [6a 6b 6c 7a 7b 7c], to run only some parts."""
import sys
import time
import numpy as np
import scipy.sparse as sp
from iterative_methods import *
from chap4_5_examples import convection3d, diffusion3d, factorize
nm = np.linalg.norm


def lin(n, a=1.0):
    return sp.diags([-a, 2*a, -a], [-1, 0, 1], shape=(n, n))


def geo(d):
    return lambda A: interpolate((round(A.shape[0]**(1/d)) - 1)//2, d)


def factor(H, b, nu, gamma, om, tol=1e-6, kmax=300):
    """cycles until tol and mean reduction factor in the last three"""
    x = 0*b; A = H[0][0]; h = [nm(b)]
    while h[-1] > tol*h[0] and len(h) <= kmax:
        x = cycle(H, b, x, nu, gamma, om); h.append(nm(b - A @ x))
    return len(h) - 1, round((h[-1]/h[-4])**(1/3), 2)


def cgmg(A, H, b, om, tol=1e-6):
    t = time.time()
    k = pcg(lambda z: A @ z, lambda r: cycle(H, r, 0*r, 1, 1, om), b, 0*b, tol, 500)[1]
    return k, round(time.time() - t, 2)


def opcompl(H):
    return round(sum(sp.csr_matrix(a).nnz for a, _ in H)/H[0][0].nnz, 2)


def p6a():
    print("6a Poisson on the cube, omega=6/7: cycles and factor of V(1,1), V(2,2), W(1,1); CG+V(1,1); CG")
    for n in (15, 31, 63, 127):
        A = poisson3d(n); b = np.random.default_rng(0).standard_normal(n**3); H = hierarchy(A, geo(3), 30)
        t = time.time(); kc = conjgrad(lambda z: A @ z, b, 0*b, 1e-6, 999)[1]; tc = round(time.time()-t, 2)
        r = []
        for nu, g in ((1, 1), (2, 1), (1, 2)):
            t = time.time(); r.append(factor(H, b, nu, g, 6/7) + (round(time.time()-t, 2),))
        print("  n", n, r, "CG+V", cgmg(A, H, b, 6/7), "CG", kc, tc, "complexity", opcompl(H), "levels", len(H), flush=True)


def p6c(ns=(15, 31, 63, 127)):
    print("6c full multigrid, V(2,2): n, discretization error and total error with 1, 2, and 3 cycles per level, cycles starting from zero")
    for n in ns:
        t = np.arange(1, n+1)/(n+1); g = (t - t*t)*np.exp(t); s = -(t*t + 3*t)*np.exp(t)        # g'' = s
        k3 = lambda a, b, c: np.kron(a, np.kron(b, c)); u = k3(g, g, g)
        b = -(k3(s, g, g) + k3(g, s, g) + k3(g, g, s))/(n+1)**2
        A = poisson3d(n); H = hierarchy(A, geo(3), 30); er = lambda v, w: abs(v - w).max()/u.max()
        y = pcg(lambda z: A @ z, lambda r: cycle(H, r, 0*r, 1, 1, 6/7), b, 0*b, 1e-11, 60)[0]
        r = [f"{er(full_multigrid(H, b, k, 2, 6/7), u):.2e}" for k in (1, 2, 3)]
        x = 0*b; k = 0
        while er(x, u) > 1.1*er(y, u): x = cycle(H, b, x, 2, 1, 6/7); k += 1
        print("  ", n, f"{er(y, u):.2e}", r, k, flush=True)


def p6b():
    print("6b anisotropy on the square n=63: eps, geometric V(1,1), CG+V, semi, RS, SA, CG")
    n = 63; b = np.random.default_rng(1).standard_normal(n*n); I = sp.identity(n)
    for e in (1, .1, .01, .001):
        A = sp.csr_matrix(e*sp.kron(lin(n), I) + sp.kron(I, lin(n)))
        H = hierarchy(A, geo(2), 30); r = [factor(H, b, 1, 1, .8), cgmg(A, H, b, .8)[0]]
        # coarsens only in the strong direction
        G = hierarchy(A, lambda B: sp.csr_matrix(sp.kron(I, interpolate((B.shape[0]//n - 1)//2, 1))), n)
        r += [("semi", factor(G, b, 1, 1, .8), cgmg(A, G, b, .8)[0])]
        for f in (interp_rs, interp_sa):
            G = hierarchy(A, f, 50); r += [(f.__name__, [a.shape[0] for a, _ in G][:3], cgmg(A, G, b, 2/3)[0], opcompl(G))]
        print("  ", e, r, "CG", conjgrad(lambda z: A @ z, b, 0*b, 1e-6, 2000)[1], flush=True)


def jumps(n, c, g):
    """cubes of side 5 with conductivity 1 or c, drawn at random"""
    m = n//5 + 1
    k = np.where(g.random((m, m, m)) < .5, 1.0, c)
    return np.kron(k, np.ones((5, 5, 5)))[:n, :n, :n]


def p7b():
    print("7b random coefficients n=31, tol 1e-8: c, steps of diag, IC(0), geom, RS, SA")
    n = 31; b = np.random.default_rng(3).standard_normal(n**3)
    for c in (1, 1e2, 1e4, 1e6):
        A = diffusion3d(jumps(n, c, np.random.default_rng(2))); P = lambda z: A @ z; d = A.diagonal()
        r = [pcg(P, lambda z: z/d, b, 0*b, 1e-8, 5000)[1], pcg(P, factorize(A), b, 0*b, 1e-8, 5000)[1]]
        for f, om in ((geo(3), 6/7), (interp_rs, 2/3), (interp_sa, 2/3)):
            H = hierarchy(A, f, 100); r.append((cgmg(A, H, b, om, 1e-8)[0], opcompl(H)))
        print("  ", c, r, flush=True)


def p7a():
    print("7a Poisson on the cube, tol 1e-6, n: CG, IC(0), RS, SA (steps, time, setup, complexity, sizes)")
    for n in (20, 40, 80):
        A = poisson3d(n); b = np.random.default_rng(6).standard_normal(n**3); P = lambda z: A @ z
        R = factorize(A); t = time.time(); k = pcg(P, R, b, 0*b, 1e-6, 999)[1]; r = [("IC", k, round(time.time()-t, 2))]
        t = time.time(); r.append(("CG", conjgrad(P, b, 0*b, 1e-6, 999)[1], round(time.time()-t, 2)))
        for f in (interp_rs, interp_sa):
            t = time.time(); H = hierarchy(A, f, 100); tp = round(time.time()-t, 2)
            r.append((f.__name__,) + cgmg(A, H, b, 2/3) + (tp, opcompl(H), factor(H, b, 1, 1, 2/3), [a.shape[0] for a, _ in H]))
        print("  n", n, r, flush=True)


def p7c():
    print("7c convection-diffusion n=31: gamma, GMRES and BiCGSTAB products without and with RS on the right, ILU(0)")
    n = 31; b = np.random.default_rng(5).standard_normal(n**3)
    for gm in (0., .2, .8, 5.):
        A = convection3d(n, gm); P = lambda z: A @ z; H = hierarchy(A, interp_rs, 100)
        r = [len(gmres(P, b, 0*b, 200, 1e-6)[1])-1]
        for M in (factorize(A), lambda q: cycle(H, q, 0*q, 1, 1, 2/3)):
            Q = lambda z: A @ M(z)
            r += [len(gmres(Q, b, 0*b, 100, 1e-6)[1])-1, 2*bicgstab(Q, b, 0*b, 1e-6, 200)[1]]
        print("  ", gm, r, opcompl(H), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("6a", "6b", "6c", "7a", "7b", "7c"):
        globals()["p" + name]()
