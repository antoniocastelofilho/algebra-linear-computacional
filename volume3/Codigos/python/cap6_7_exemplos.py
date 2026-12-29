"""Reproduz os números dos capítulos 6 e 7 do volume 3.
Uso: python3 cap6_7_exemplos.py [6a 6b 6c 7a 7b 7c], para rodar só algumas partes."""
import sys
import time
import numpy as np
import scipy.sparse as sp
from metodos_iterativos import *
from cap4_5_exemplos import conveccao3d, difusao3d, fatora
nm = np.linalg.norm


def lin(n, a=1.0):
    return sp.diags([-a, 2*a, -a], [-1, 0, 1], shape=(n, n))


def geo(d):
    return lambda A: interpola((round(A.shape[0]**(1/d)) - 1)//2, d)


def fator(H, b, nu, gama, om, tol=1e-6, kmax=300):
    """ciclos até tol e fator médio de redução nos últimos três"""
    x = 0*b; A = H[0][0]; h = [nm(b)]
    while h[-1] > tol*h[0] and len(h) <= kmax:
        x = ciclo(H, b, x, nu, gama, om); h.append(nm(b - A @ x))
    return len(h) - 1, round((h[-1]/h[-4])**(1/3), 2)


def gcmg(A, H, b, om, tol=1e-6):
    t = time.time()
    k = gradprec(lambda z: A @ z, lambda r: ciclo(H, r, 0*r, 1, 1, om), b, 0*b, tol, 500)[1]
    return k, round(time.time() - t, 2)


def compl(H):
    return round(sum(sp.csr_matrix(a).nnz for a, _ in H)/H[0][0].nnz, 2)


def p6a():
    print("6a Poisson no cubo, omega=6/7: ciclos e fator de V(1,1), V(2,2), W(1,1); GC+V(1,1); GC")
    for n in (15, 31, 63, 127):
        A = poisson3d(n); b = np.random.default_rng(0).standard_normal(n**3); H = hierarquia(A, geo(3), 30)
        t = time.time(); kc = gradconj(lambda z: A @ z, b, 0*b, 1e-6, 999)[1]; tc = round(time.time()-t, 2)
        r = []
        for nu, g in ((1, 1), (2, 1), (1, 2)):
            t = time.time(); r.append(fator(H, b, nu, g, 6/7) + (round(time.time()-t, 2),))
        print("  n", n, r, "GC+V", gcmg(A, H, b, 6/7), "GC", kc, tc, "complexidade", compl(H), "níveis", len(H), flush=True)


def p6c(ns=(15, 31, 63, 127)):
    print("6c multigrid completo, V(2,2): n, erro de discretização e erro total com 1, 2 e 3 ciclos por nível, ciclos partindo de zero")
    for n in ns:
        t = np.arange(1, n+1)/(n+1); g = (t - t*t)*np.exp(t); s = -(t*t + 3*t)*np.exp(t)        # g'' = s
        k3 = lambda a, b, c: np.kron(a, np.kron(b, c)); u = k3(g, g, g)
        b = -(k3(s, g, g) + k3(g, s, g) + k3(g, g, s))/(n+1)**2
        A = poisson3d(n); H = hierarquia(A, geo(3), 30); er = lambda v, w: abs(v - w).max()/u.max()
        y = gradprec(lambda z: A @ z, lambda r: ciclo(H, r, 0*r, 1, 1, 6/7), b, 0*b, 1e-11, 60)[0]
        r = [f"{er(completo(H, b, k, 2, 6/7), u):.2e}" for k in (1, 2, 3)]
        x = 0*b; k = 0
        while er(x, u) > 1.1*er(y, u): x = ciclo(H, b, x, 2, 1, 6/7); k += 1
        print("  ", n, f"{er(y, u):.2e}", r, k, flush=True)


def p6b():
    print("6b anisotropia no quadrado n=63: eps, V(1,1) geométrico, GC+V, semi, RS, SA, GC")
    n = 63; b = np.random.default_rng(1).standard_normal(n*n); I = sp.identity(n)
    for e in (1, .1, .01, .001):
        A = sp.csr_matrix(e*sp.kron(lin(n), I) + sp.kron(I, lin(n)))
        H = hierarquia(A, geo(2), 30); r = [fator(H, b, 1, 1, .8), gcmg(A, H, b, .8)[0]]
        # engrossa só na direção forte
        G = hierarquia(A, lambda B: sp.csr_matrix(sp.kron(I, interpola((B.shape[0]//n - 1)//2, 1))), n)
        r += [("semi", fator(G, b, 1, 1, .8), gcmg(A, G, b, .8)[0])]
        for f in (interp_rs, interp_sa):
            G = hierarquia(A, f, 50); r += [(f.__name__, [a.shape[0] for a, _ in G][:3], gcmg(A, G, b, 2/3)[0], compl(G))]
        print("  ", e, r, "GC", gradconj(lambda z: A @ z, b, 0*b, 1e-6, 2000)[1], flush=True)


def saltos(n, c, g):
    """cubos de lado 5 com condutividade 1 ou c, sorteada"""
    m = n//5 + 1
    k = np.where(g.random((m, m, m)) < .5, 1.0, c)
    return np.kron(k, np.ones((5, 5, 5)))[:n, :n, :n]


def p7b():
    print("7b coeficientes sorteados n=31, tol 1e-8: c, passos de diag, IC(0), geom, RS, SA")
    n = 31; b = np.random.default_rng(3).standard_normal(n**3)
    for c in (1, 1e2, 1e4, 1e6):
        A = difusao3d(saltos(n, c, np.random.default_rng(2))); P = lambda z: A @ z; d = A.diagonal()
        r = [gradprec(P, lambda z: z/d, b, 0*b, 1e-8, 5000)[1], gradprec(P, fatora(A), b, 0*b, 1e-8, 5000)[1]]
        for f, om in ((geo(3), 6/7), (interp_rs, 2/3), (interp_sa, 2/3)):
            H = hierarquia(A, f, 100); r.append((gcmg(A, H, b, om, 1e-8)[0], compl(H)))
        print("  ", c, r, flush=True)


def p7a():
    print("7a Poisson no cubo, tol 1e-6, n: GC, IC(0), RS, SA (passos, tempo, preparação, complexidade, tamanhos)")
    for n in (20, 40, 80):
        A = poisson3d(n); b = np.random.default_rng(6).standard_normal(n**3); P = lambda z: A @ z
        R = fatora(A); t = time.time(); k = gradprec(P, R, b, 0*b, 1e-6, 999)[1]; r = [("IC", k, round(time.time()-t, 2))]
        t = time.time(); r.append(("GC", gradconj(P, b, 0*b, 1e-6, 999)[1], round(time.time()-t, 2)))
        for f in (interp_rs, interp_sa):
            t = time.time(); H = hierarquia(A, f, 100); tp = round(time.time()-t, 2)
            r.append((f.__name__,) + gcmg(A, H, b, 2/3) + (tp, compl(H), fator(H, b, 1, 1, 2/3), [a.shape[0] for a, _ in H]))
        print("  n", n, r, flush=True)


def p7c():
    print("7c convecção-difusão n=31: gama, produtos GMRES e BiCGSTAB sem e com RS à direita, ILU(0)")
    n = 31; b = np.random.default_rng(5).standard_normal(n**3)
    for gm in (0., .2, .8, 5.):
        A = conveccao3d(n, gm); P = lambda z: A @ z; H = hierarquia(A, interp_rs, 100)
        r = [len(gmres(P, b, 0*b, 200, 1e-6)[1])-1]
        for M in (fatora(A), lambda q: ciclo(H, q, 0*q, 1, 1, 2/3)):
            Q = lambda z: A @ M(z)
            r += [len(gmres(Q, b, 0*b, 100, 1e-6)[1])-1, 2*bicgstab(Q, b, 0*b, 1e-6, 200)[1]]
        print("  ", gm, r, compl(H), flush=True)


if __name__ == "__main__":
    for nome in sys.argv[1:] or ("6a", "6b", "6c", "7a", "7b", "7c"):
        globals()["p" + nome]()
