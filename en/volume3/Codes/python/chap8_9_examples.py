"""Recomputes the numbers and the figures of Chapters 8 and 9 of Volume 3.
Usage: python3 chap8_9_examples.py [8 91 92 93 94 95], to run only some parts."""
import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, spsolve_triangular
from iterative_methods import *
from chap4_5_examples import diffusion3d, factorize
from chap6_7_examples import jumps
nm = np.linalg.norm


def blur(n=200, sigma=.03):
    t = (np.arange(n) + .5)/n
    K = np.exp(-(t[:, None] - t)**2/(2*sigma**2))/(n*sigma*np.sqrt(2*np.pi))
    return K, np.where((t > .2) & (t < .4), 1., 0) + np.maximum(0, 1 - abs(t - .7)/.15)


def p8():
    print("8a accuracy: A 200x20, kappa=10^p; relative error of QR, LSQR (60 steps), and CG with A^T A formed")
    g = np.random.default_rng(0); U = np.linalg.qr(g.standard_normal((200, 20)))[0]; V = np.linalg.qr(g.standard_normal((20, 20)))[0]
    for p in (2, 4, 6):
        A = U @ np.diag(np.r_[1, .5*np.ones(8), .1**p*np.linspace(1, 2, 11)]) @ V.T; x = np.ones(20); b = A @ x
        xq = np.linalg.lstsq(A, b, rcond=None)[0]; N = A.T @ A
        print("  ", p, [f"{nm(z-x)/nm(x):.0e}" for z in (xq, lsqr(lambda z: A @ z, lambda z: A.T @ z, b, 0, 60)[0], conjgrad(lambda z: N @ z, A.T @ b, 0*x, 0, 60)[0])])
    K, x = blur(); U, s, Vt = np.linalg.svd(K); P = lambda z: K @ z; Q = lambda z: K.T @ z
    e = np.random.default_rng(1).standard_normal(200); e *= .01*nm(K @ x)/nm(e); b = K @ x + e
    print("8b semiconvergence, noise 1%: k, error, ||r||/||b||, ||x_k||/||x||")
    er = [nm(cgls(P, Q, b, 0, k)[0] - x)/nm(x) for k in range(1, 201)]
    h = lsqr(P, Q, b, 0, 200)[1]
    for k in (1, 2, 5, 10, 14, 22, 50, 100, 200):
        print("  ", k, round(er[k-1], 3), round(h[k]/nm(b), 4), round(nm(cgls(P, Q, b, 0, k)[0])/nm(x), 3))
    print("   best k", int(np.argmin(er))+1, min(er), "discrepancy (1.05)", next(k for k in range(200) if h[k] <= 1.05*nm(e)), "noise/||b||", nm(e)/nm(b))
    print("   optimal Tikhonov", min((round(nm(Vt.T @ (s/(s*s+m*m)*(U.T @ b)) - x)/nm(x), 4), round(m, 4)) for m in 10.**np.arange(-4, 0, .02)),
          "Landweber", [(k, round(nm(landweber(P, Q, b, 1/s[0]**2, k) - x)/nm(x), 3)) for k in (10, 100, 1000, 10000)])
    for k in (5, 22):       # filter factors
        f = (Vt @ cgls(P, Q, b, 0, k)[0])*s/(U.T @ b); print("   filters k", k, [(j, round(s[j], 3), round(f[j], 3)) for j in (0, 5, 10, 15, 20, 25, 30, 35)])
    m = .02; print("   Tikhonov filters .02", [round(s[j]**2/(s[j]**2+m*m), 3) for j in (0, 5, 10, 15, 20, 25, 30, 35)])
    print("8c Tikhonov by the augmented system: LSQR steps, tol 1e-8", [(m, len(lsqr(lambda z: np.r_[K @ z, m*z], lambda w: K.T @ w[:200] + m*w[200:], np.r_[b, 0*x], 1e-8, 2000)[1])-1) for m in (.2, .02, .002)])
    g = np.random.default_rng(0); n = 300; W = np.linalg.qr(g.standard_normal((n, n)))[0]
    A = g.standard_normal((30000, n)) @ (W*np.logspace(0, -6, n)) @ W.T; b = A @ np.ones(n) + g.standard_normal(30000)
    print("8d sample of rows, A 30000x300, kappa", f"{np.linalg.cond(A):.1e}"); t = time.time(); xq = np.linalg.lstsq(A, b, rcond=None)[0]; print("   lstsq", round(time.time()-t, 2)); mr = nm(b - A @ xq)
    for q in (2, 4, 10):
        R = np.linalg.qr(A[g.choice(30000, q*n, replace=False)], mode="r"); S = np.linalg.inv(R); y, h = lsqr(lambda z: A @ (S @ z), lambda w: S.T @ (A.T @ w), b, 1e-10, 999); print("  ", q, "n rows: kappa(AR^-1)", round(np.linalg.cond(A @ S), 2), "steps", len(h)-1, "||r||/min-1", f"{nm(b-A@(S@y))/mr-1:.0e}")
    print("   without preconditioning", len(lsqr(lambda z: A @ z, lambda w: A.T @ w, b, 1e-10, 3000)[1])-1)
    g = np.random.default_rng(5); A = sp.random(20000, 2000, .002, random_state=5, format="csr") @ sp.diags(10**g.uniform(-2, 2, 2000)); b = g.standard_normal(20000); d = np.sqrt(np.asarray(A.multiply(A).sum(0)).ravel()); d[d == 0] = 1
    print("8e columns on different scales:", [len(lsqr(lambda z: C @ z, lambda w: C.T @ w, b, 1e-8, 3000)[1])-1 for C in (A, sp.csr_matrix(A @ sp.diags(1/d)))])


def p91(ns=(20, 30, 40, 50)):
    print("9.1 Poisson and jumps (c=10^4), tol 1e-8: n, sparse LU (setup, solution, nnz(L)/nnz(A)), IC(0), and AMG (steps, setup, solution)")
    for n in ns:
        b = np.random.default_rng(3).standard_normal(n**3)
        for name, A in (("Poisson", poisson3d(n)), ("jumps", diffusion3d(jumps(n, 1e4, np.random.default_rng(2))))):
            P = lambda z: A @ z; r = []
            t = time.time(); F = splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); a = time.time()
            x = F.solve(b); r.append(("LU", round(a-t, 2), round(time.time()-a, 3), round(F.L.nnz/A.nnz, 1)))
            M = factorize(A); t = time.time(); r.append(("IC", pcg(P, M, b, 0*b, 1e-8, 5000)[1], round(time.time()-t, 2)))
            t = time.time(); H = hierarchy(A, interp_sa, 100); a = time.time()
            k = pcg(P, lambda z: cycle(H, z, 0*z, 1, 1, 2/3), b, 0*b, 1e-8, 500)[1]; r.append(("SA", k, round(a-t, 2), round(time.time()-a, 2)))
            t = time.time(); H = hierarchy(A, interp_rs, 100); a = time.time()
            k = pcg(P, lambda z: cycle(H, z, 0*z, 1, 1, 2/3), b, 0*b, 1e-8, 500)[1]; r.append(("RS", k, round(a-t, 2), round(time.time()-a, 2)))
            print("  ", n, name, r, flush=True)


def p92():
    print("9.2 heat on the cube n=31, until t=0.1: time steps, tau/h^2, kappa, CG/step, AMG/step, starting from u and from 0; error")
    n = 31; h = 1/(n+1); A = poisson3d(n)/h**2; s = np.sin(np.pi*h*np.arange(1, n+1)); g = np.random.default_rng(0)
    u0 = np.einsum("i,j,k->ijk", s, s, s).ravel(); l = 12/h**2*np.sin(np.pi*h/2)**2
    x = h*np.arange(1, n+1); v = (np.abs(x-.5) < .25)*1.; w0 = np.einsum("i,j,k->ijk", v, v, v).ravel()
    for m in (1000, 100, 10):
        tau = .1/m; d = 1 + tau*6/h**2; q = min(m, 100)
        u, k = heat(A, w0, tau, q, lambda r: r/d, 1e-6)
        B = sp.csr_matrix(sp.identity(n**3) + tau*A); H = hierarchy(B, interp_rs, 100)
        _, ka = heat(A, w0, tau, q, lambda r: cycle(H, r, 0*r, 1, 1, 2/3), 1e-6)
        k0 = conjgrad(lambda p: B @ p, w0, 0*w0, 1e-6, 999)[1]
        print("  ", m, round(tau/h**2, 2), "kappa", round((1+tau*12/h**2*np.cos(np.pi*h/2)**2)/(1+tau*l), 1), k/q, ka/q, "from zero:", k0,
              "error in mode 1:", round(abs((1+tau*l)**-m/np.exp(-3*np.pi**2*.1)-1), 3), flush=True)


def circular_wind(n, eps, upwind):
    """-eps lap u + b.grad u on the square, circular wind; centered or upwind differences, times h^2"""
    h = 1/(n+1); x = h*np.arange(1, n+1); X, Y = np.meshgrid(x, x); bx = (2*(2*Y-1)*(1-(2*X-1)**2)).ravel(); by = (-2*(2*X-1)*(1-(2*Y-1)**2)).ravel()
    T = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n)); I = sp.identity(n); D = sp.diags([-1., 1.], [-1, 1], shape=(n, n))
    A = eps*(sp.kron(I, T) + sp.kron(T, I)); Dx, Dy = sp.kron(I, D), sp.kron(D, I); A = A + h/2*(sp.diags(bx) @ Dx + sp.diags(by) @ Dy)
    if upwind: A = A + h/2*(sp.diags(abs(bx)) @ sp.kron(I, T) + sp.diags(abs(by)) @ sp.kron(T, I))
    return sp.csr_matrix(A)


def ilu(A, tol):
    F = splu if tol == 0 else None
    from scipy.sparse.linalg import spilu
    F = spilu(sp.csc_matrix(A), drop_tol=tol, fill_factor=10); return F.solve, (F.L.nnz + F.U.nnz)/A.nnz


def p93():
    print("9.3 circular wind n=100: eps, scheme: GMRES(30) and BiCGSTAB without (diag) and with ILUT(1e-2), products; fill-in")
    from chap4_5_examples import restarted
    n = 100; h = 1/(n+1); b = h*h*np.ones(n*n)
    for eps in (1, .1, .01, .001):
        for upwind in (False, True):
            A = circular_wind(n, eps, upwind); r = []; dd = A.diagonal(); M, c = ilu(A, 1e-2)
            for R in (lambda z: z/dd, M):
                Q = lambda z: A @ R(z); y, k = restarted(Q, b, 30, 1e-8, 3000); z, k2 = bicgstab(Q, b, 0*b, 1e-8, 1500); r += [(k, f"{nm(b-Q(y))/nm(b):.0e}"), (2*k2, f"{nm(b-Q(z))/nm(b):.0e}")]
            x = R(y); print("  ", eps, "upwind" if upwind else "centered", "Pe", round(2*h/2/eps, 2), r, "fill", round(c, 1), "min,max u", round(x.min(), 3), round(x.max(), 3), flush=True)

    print("9.3 largest value of u, eps=0.001: n, centered, upwind")
    for n in (50, 100, 200, 400):
        b = np.ones(n*n)/(n+1)**2
        print("  ", n, [round(splu(sp.csc_matrix(circular_wind(n, .001, c))).solve(b).max(), 2) for c in (False, True)], flush=True)


def phantom(n):
    y, x = np.mgrid[0:n, 0:n]; x = (x + .5)/n*2 - 1; y = (y + .5)/n*2 - 1; f = np.zeros((n, n))
    for v, a, b, x0, y0, t in ((1, .72, .95, 0, 0, 0), (-.7, .64, .86, 0, 0, 0), (-.2, .13, .34, .25, 0, .3), (-.2, .18, .42, -.25, 0, -.3),
                               (.3, .22, .24, 0, -.4, 0), (.4, .06, .06, 0, .1, 0), (.4, .05, .05, -.1, .6, 0), (.4, .05, .05, .12, .6, 0)):
        c, s = np.cos(t), np.sin(t); u, w = (x-x0)*c + (y-y0)*s, -(x-x0)*s + (y-y0)*c; f[(u/a)**2 + (w/b)**2 <= 1] += v
    return f


def p94(figure=True):
    print("9.4 tomography 64x64, 45 angles, 95 rays, noise 2%")
    n = 64; A = tomography(n, np.arange(45)*np.pi/45, 95); f = phantom(n); x = f.ravel(); P = lambda z: A @ z; Q = lambda z: A.T @ z
    e = np.random.default_rng(0).standard_normal(A.shape[0]); y = A @ x; e *= .02*nm(y)/nm(e); b = y + e
    print("   A", A.shape, "nnz", A.nnz, "per row", A.nnz/A.shape[0])
    def hist(b, K):     # CGLS iterates
        z = 0*x; r = b.copy(); s = Q(r); p = s; rho = s @ s; H = [z]; R = [nm(r)]
        for _ in range(K):
            q = P(p); a = rho/(q @ q); z = z + a*p; r = r - a*q; s = Q(r); rho, o = s @ s, rho; p = s + rho/o*p; H.append(z); R.append(nm(r))
        return H, R
    for name, bb in (("without noise", y), ("with noise", b)):
        H, R = hist(bb, 300); er = [nm(z-x)/nm(x) for z in H]; k = int(np.argmin(er)); print("   CGLS", name, [(j, round(er[j], 3)) for j in (1, 5, 10, 20, 50, 100, 300)], "best", k, round(er[k], 3))
    print("   discrepancy", next(j for j, r in enumerate(R) if r <= 1.05*nm(e)), "error", round(er[next(j for j, r in enumerate(R) if r <= 1.05*nm(e))], 3))
    p, c, v = A.indptr, A.indices, A.data; w = np.array([v[p[i]:p[i+1]] @ v[p[i]:p[i+1]] for i in range(A.shape[0])]); g = np.random.default_rng(1)
    for name, om in (("natural", 1), ("random", 1), ("random, omega 0.2", .2)):
        z = 0*x; ek = []
        for k in range(20):
            for i in (np.arange(A.shape[0]) if name == "natural" else g.permutation(A.shape[0])):
                if w[i] > 0: j = slice(p[i], p[i+1]); z[c[j]] += om*(b[i] - v[j] @ z[c[j]])/w[i]*v[j]
            ek.append(nm(z-x)/nm(x))
        print("   Kaczmarz", name, [(k, round(ek[k-1], 3)) for k in (1, 2, 3, 5, 10, 20)], "best", int(np.argmin(ek))+1, round(min(ek), 3), flush=True)
    if figure:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        k = int(np.argmin(er))
        for name, im in (("original", f), ("k3", H[3]), ("best", H[k]), ("k300", H[300])):
            plt.imsave(f"../../Figures/tomo_{name}.png", np.kron(np.clip(im.reshape(n, n), 0, 1), np.ones((4, 4))), cmap="gray", vmin=0, vmax=1)


def web(n, g):
    """random links with preference for popular and neighboring pages; 10% without links"""
    gr = np.minimum(g.zipf(1.8, n), 200)*(g.random(n) > .1); org = np.repeat(np.arange(n), gr); m = len(org)
    pop = (n*g.random(m)**3).astype(int); nbr = (org + g.integers(-50, 51, m)) % n; dst = np.where(g.random(m) < .6, nbr, pop)
    B = sp.csc_matrix((np.ones(m), (dst, org)), shape=(n, n)); B.data[:] = 1; s = np.asarray(B.sum(0)).ravel(); return sp.csr_matrix(B @ sp.diags(np.divide(1., s, out=0*s, where=s > 0)))


def p95():
    n = 100000; P = web(n, np.random.default_rng(0)); print("9.5 PageRank n", n, "links", P.nnz, "tol 1e-8: alpha, Jacobi, GS, GMRES, BiCGSTAB (products)")
    one = np.ones(n)
    for a in (.85, .95, .99):
        y = one.copy(); k = 0; t = time.time()
        while abs(r := one - y + a*(P @ y)).sum() > 1e-8*n: y = y + r; k += 1
        tj = time.time()-t; t = time.time(); x, kg = pagerank_gs(P, a, 1e-8, 5000); tg = time.time()-t
        M = lambda z: z - a*(P @ z); z, h = gmres(M, one, one/(1-a), 150, 1e-9); w, kb = bicgstab(M, one, one/(1-a), 1e-9, 999)
        print("  ", a, k, round(tj, 2), kg, round(tg, 2), len(h)-1, 2*kb, "error", abs(x - y/y.sum()).sum(), abs(z/z.sum()-y/y.sum()).sum(), "predicted", round(np.log(1e-8)/np.log(a)), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("8", "91", "92", "93", "94", "95"):
        globals()["p" + name]()
