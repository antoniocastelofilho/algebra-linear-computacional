"""Recomputes the numbers of Chapters 2 and 3 of Volume 3."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from iterative_methods import poisson3d, chebyshev, conjgrad, steepest_descent


def sweep(A, b, om, tol):
    M = sp.csc_matrix(sp.tril(A, -1) + sp.diags(A.diagonal()/om))
    F = splu(M, permc_spec="NATURAL", diag_pivot_thresh=0.0)
    x, r, k = 0*b, b, 0
    while np.linalg.norm(r) > tol*np.linalg.norm(b):
        x = x + F.solve(r); r = b - A @ x; k += 1
    return k


def jacobi(A, b, tol):
    r, k, d = b, 0, A.diagonal()
    while np.linalg.norm(r) > tol*np.linalg.norm(b):
        r = r - A @ (r/d); k += 1
    return k


if __name__ == "__main__":
    print("n, Jacobi, GS, SOR, Cheb-Jacobi, steepest descent, CG; tol 1e-6, b=1")
    for n in (10, 20, 40):
        A, b, h = poisson3d(n), np.ones(n**3), 1/(n+1)
        P = lambda z: A @ z
        w, ro = 2/(1+np.sin(np.pi*h)), np.cos(np.pi*h)
        print(n, jacobi(A, b, 1e-6), sweep(A, b, 1, 1e-6), sweep(A, b, w, 1e-6),
              chebyshev(P, lambda r: r/6, b, ro, 1e-6, 10**5)[1],
              steepest_descent(P, b, 0*b, 1e-6, 10**5)[1], conjgrad(P, b, 0*b, 1e-6, 10**5)[1], f"w={w:.4f}", flush=True)
    n = 20; A, b = poisson3d(n), np.ones(n**3)
    print("SOR n=20:", [(om, sweep(A, b, om, 1e-6)) for om in (1, 1.2, 1.4, 1.6, 1.7, 1.74, 1.8, 1.9, 1.95)])
    g = np.random.default_rng(3); b = g.standard_normal(n**3)
    print("random b n=20:", jacobi(A, b, 1e-6), sweep(A, b, 1, 1e-6), conjgrad(lambda z: A @ z, b, 0*b, 1e-6, 9999)[1])
    print("Clustering, order 1000, kappa=1e4 (tol 1e-8)")
    m = 1000; b = np.ones(m)
    cases = {"uniform": np.linspace(1, 1e4, m),
             "geometric": np.geomspace(1, 1e4, m),
             "[1,2] and 5 large": np.r_[np.linspace(1, 2, m-5), np.geomspace(1e3, 1e4, 5)],
             "[5000,10000] and 5 small": np.r_[np.linspace(1, 5, 5), np.linspace(5e3, 1e4, m-5)],
             "5 values": np.repeat([1, 10, 100, 1000, 1e4], 200)}
    for s, d in cases.items():
        print("  ", s, conjgrad(lambda z: d*z, b, 0*b, 1e-8, 10**5)[1])
    print("Rounding: Strakos n=24")
    m = 24; i = np.arange(1, m+1)
    for q in (0.6, 0.8, 1.0):
        d = .1 + (i-1)/(m-1)*(100-.1)*q**(m-i)
        b = np.ones(m)/np.sqrt(m); xs = b/d; na = lambda e: np.sqrt(e @ (d*e))
        def errors(orth):
            x, r = 0*b, b.copy(); p = r; R = [r/np.linalg.norm(r)]; out = [1.]
            for k in range(60):
                Q = d*p; a = r@r/(p@Q); x = x+a*p; s = r-a*Q
                if orth:
                    for _ in (0, 1):
                        for v in R: s = s-(v@s)*v
                bt = s@s/(r@r); p = s+bt*p; r = s
                out.append(na(xs-x)/na(xs))
                if np.linalg.norm(r) < 1e-15 or (orth and len(R) == m): break
                R.append(r/np.linalg.norm(r))
            return out
        A1, A2 = errors(False), errors(True)
        f = lambda L: [f"{L[k]:.1e}" if k < len(L) else "-" for k in (6, 12, 18, 24, 30, 36, 42, 48)]
        print("  q", q, f(A1), f(A2))
    print("Exercise: extreme eigenvalues of T_k, Poisson on the cube, n=20")
    A = poisson3d(20); b = np.random.default_rng(5).standard_normal(8000); r = b.copy(); p = r; al, be = [], []
    for k in range(1, 51):
        Q = A @ p; a = r@r/(p@Q); s = r-a*Q; bt = s@s/(r@r); p = s+bt*p; r = s
        al.append(a); be.append(bt)
        if k in (5, 10, 20, 30, 40, 50):
            d = 1/np.array(al); d[1:] += np.array(be[:-1])/al[:-1]; e = -np.sqrt(be[:-1])/al[:-1]
            w = np.linalg.eigvalsh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1)); print("  ", k, w[0].round(4), w[-1].round(3), (w[-1]/w[0]).round(1))
    print("Updated x true residual, kappa=1e8")
    m = 200; d = np.geomspace(1e-8, 1, m); b = d*np.ones(m); x = 0*b; r = b.copy(); p = r
    for k in range(1, 3001):
        Q = d*p; a = r@r/(p@Q); x = x+a*p; s = r-a*Q; p = s+(s@s)/(r@r)*p; r = s
        if k in (100, 500, 1000, 2000, 3000): print("  ", k, f"{np.linalg.norm(r)/np.linalg.norm(b):.1e} {np.linalg.norm(b-d*x)/np.linalg.norm(b):.1e}")
        if r@r == 0: break
