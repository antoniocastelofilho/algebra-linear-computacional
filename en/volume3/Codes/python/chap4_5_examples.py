"""Recomputes the numbers of Chapters 4 and 5 of Volume 3."""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from iterative_methods import *
nm = np.linalg.norm


def convection3d(n, gamma):
    """Poisson on the cube plus transport in one direction."""
    I = sp.identity(n)
    C = sp.diags([-gamma, gamma], [-1, 1], shape=(n, n))
    return sp.csr_matrix(poisson3d(n) + sp.kron(C, sp.kron(I, I)))


def diffusion3d(k):
    """-div(k grad u) on the cube, k per cell, harmonic mean on the faces."""
    n = k.shape[0]; N = n**3; id = np.arange(N).reshape(n, n, n)
    A = sp.csr_matrix((N, N)); d = np.zeros((n, n, n))
    for e in range(3):
        a = np.moveaxis(k, e, 0); i = np.moveaxis(id, e, 0); D = np.moveaxis(d, e, 0)
        c = 2*a[1:]*a[:-1]/(a[1:]+a[:-1]); p, q = i[1:].ravel(), i[:-1].ravel()
        B = sp.coo_matrix((-c.ravel(), (p, q)), shape=(N, N)); A = A + B + B.T
        D[1:] += c; D[:-1] += c; D[0] += a[0]; D[-1] += a[-1]
    return sp.csr_matrix(A + sp.diags(d.ravel()))


def factorize(A, omega=None, modified=False):
    """M = (E+L) E^{-1} (E+U): SSOR (with omega) or incomplete LU without
    fill-in, for matrices whose graph has no triangles."""
    A = sp.csr_matrix(A); A.sort_indices(); L, U = sp.tril(A, -1, "csr"), sp.triu(A, 1, "csr")
    n = A.shape[0]; d = A.diagonal(); scale = 1.0
    if omega:
        d, scale = d/omega, (2-omega)/1.0
        scale = 2-omega
    else:
        p, c, v = L.indptr, L.indices, L.data; At = sp.csc_matrix(U); At.sort_indices()
        q, w = At.indptr, At.data
        su = np.asarray(U.sum(axis=1)).ravel()
        d = d.tolist(); c = c.tolist(); v = v.tolist(); w = w.tolist(); su = su.tolist()
        for i in range(n):
            s = d[i]
            for k in range(p[i], p[i+1]):
                j = c[k]; s -= v[k]*(su[j] if modified else w[k])/d[j]
            d[i] = s
        d = np.array(d)
    opt = dict(permc_spec="NATURAL", diag_pivot_thresh=0.0)
    F1 = splu(sp.csc_matrix(L + sp.diags(d)), **opt); F2 = splu(sp.csc_matrix(U + sp.diags(d)).T.tocsc(), **opt)
    return lambda r: scale*F2.solve(d*F1.solve(r), "T")


def restarted(P, b, m, tol, maxp):
    x, h = gmres_m(P, b, 0*b, m, tol, maxp)
    return x, len(h) - 1


def stokes(n):
    """Slow flow in the closed square, n x n cells: pressures at the
    centers, velocities on the interior edges. Returns A and B, with K = [A B'; B 0]."""
    I, J = sp.identity(n), sp.identity(n-1)
    T = lambda m: sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(m, m))
    Tw = T(n) + sp.diags(np.r_[1., np.zeros(n-2), 1.])      # wall at half a cell
    G = sp.diags([1., -1.], [0, -1], shape=(n, n-1))
    A = sp.block_diag([sp.kron(Tw, J) + sp.kron(I, T(n-1)), sp.kron(T(n-1), I) + sp.kron(J, Tw)])
    return sp.csr_matrix(A), sp.csr_matrix(sp.hstack([sp.kron(I, G), sp.kron(G, I)]))


def p5s(ns=(16, 32, 64, 128)):
    print("Stokes, tol 1e-6: n, order, eigenvalues of S, steps of MINRES without M, IC(0), classical AMG, and exact A in the block of A")
    for n in ns:
        A, B = stokes(n); N = A.shape[0]; K = sp.csr_matrix(sp.bmat([[A, B.T], [B, None]])); P = lambda z: K @ z
        b = np.r_[np.random.default_rng(9).standard_normal(N), np.zeros(n*n)]
        F = splu(sp.csc_matrix(A)); C = factorize(A); H = hierarchy(A, interp_rs, 50)
        e = np.linalg.eigvalsh(B @ F.solve(B.T.toarray())) if n < 64 else np.zeros(2)
        blocks = (lambda r: r, C, lambda r: cycle(H, r, 0*r, 1, 1, 2/3), F.solve)
        k = [prec_minres(P, lambda r: np.r_[M(r[:N]), r[N:]], b, 1e-6, 5000)[1] for M in blocks]
        print("  ", n, K.shape[0], e[[1, -1]].round(3), k, flush=True)


def p5f(n=20, tol=1e-6):
    print("CG with variable preconditioner: eta, steps with the usual beta and with the flexible one")
    A = poisson3d(n); b = np.random.default_rng(6).standard_normal(n**3); P = lambda z: A @ z
    for eta in (.5, .1, .01):
        k = []
        for flex in (False, True):
            r = b.copy(); z = conjgrad(P, r, 0*r, eta, 999)[0]; p = z; rz = r @ z; j = 0
            while j < 100:
                j += 1; q = P(p); new = r - rz/(p @ q)*q
                if np.linalg.norm(new) <= tol*np.linalg.norm(b): break
                z = conjgrad(P, new, 0*r, eta, 999)[0]
                beta = z @ (new - r*flex)/rz; r = new; rz = r @ z; p = z + beta*p
            k.append(j)
        print("  ", eta, k, flush=True)


def chap4():
    n = 20; N = n**3; g = np.random.default_rng(5); b = g.standard_normal(N); K = poisson3d(n)
    j = np.arange(1, n+1); l = 4*np.sin(j*np.pi/(2*(n+1)))**2
    lam = np.sort((l[:, None, None] + l[None, :, None] + l[None, None, :]).ravel())
    print("MINRES, Poisson - sigma I, n=20")
    for s in (0., .1, .5, 1.):
        A = K - s*sp.identity(N); e = lam - s
        print(f"  sigma={s} negative={sum(e<0)} min|l|={min(abs(e)):.1e} minres={minres(lambda z: A@z, b, 1e-6, 9999)[1]}", flush=True)
    print("Convection-diffusion, n=20, products")
    for gm in (0., .2, .8, 5.):
        A = convection3d(n, gm); P = lambda z: A @ z
        print("  gamma", gm, "GMRES", len(gmres(P, b, 0*b, 250, 1e-6)[1])-1, [(m, restarted(P, b, m, 1e-6, 3000)[1]) for m in (5, 10, 30)],
              "BiCGSTAB", 2*bicgstab(P, b, 0*b, 1e-6, 1500)[1], flush=True)


def chap5():
    print("Preconditioners, Poisson cube, random b, tol 1e-6")
    for n in (10, 20, 40, 80):
        A = poisson3d(n); g = np.random.default_rng(6); b = g.standard_normal(n**3); P = lambda z: A @ z
        mu = 2*np.sin(np.pi/(2*(n+1)))**2; w = 2 - 2*np.sqrt(mu)
        out = [conjgrad(P, b, 0*b, 1e-6, 9999)[1]]
        for a in (dict(omega=1.0), dict(omega=w), {}, dict(modified=True)):
            out.append(pcg(P, factorize(A, **a), b, 0*b, 1e-6, 9999)[1])
        print(f"  n={n} CG, SSOR(1), SSOR({w:.3f}), IC(0), MIC(0):", out, flush=True)
    print("Discontinuous coefficient n=20")
    n = 20; b = np.random.default_rng(7).standard_normal(n**3)
    for c in (1, 1e2, 1e4, 1e6):
        k = np.ones((n, n, n)); k[5:15, 5:15, 5:15] = c
        A = diffusion3d(k); P = lambda z: A @ z; d = A.diagonal()
        print("  jump", c, conjgrad(P, b, 0*b, 1e-8, 9999)[1], pcg(P, lambda r: r/d, b, 0*b, 1e-8, 9999)[1], pcg(P, factorize(A), b, 0*b, 1e-8, 9999)[1], flush=True)
    print("ILU(0) in convection-diffusion, n=20: products of GMRES, GMRES(10), BiCGSTAB (right precond.)")
    for gm in (0., .2, .8, 5.):
        A = convection3d(n, gm); R = factorize(A); P = lambda z: A @ R(z)
        print("  gamma", gm, len(gmres(P, b, 0*b, 250, 1e-6)[1])-1, restarted(P, b, 10, 1e-6, 3000)[1], 2*bicgstab(P, b, 0*b, 1e-6, 1500)[1], flush=True)
    print("Schwarz, Poisson on the square 48x48")
    n = 48; T = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n)); I = sp.identity(n)
    A = (sp.kron(I, T) + sp.kron(T, I)).toarray(); S = sp.csr_matrix(A); P = lambda z: S @ z
    b = np.random.default_rng(8).standard_normal(n*n); id = np.arange(n*n).reshape(n, n)
    print("  CG", conjgrad(P, b, 0*b, 1e-6, 999)[1])
    for q in (2, 4, 8):
        m = n//q; res = []
        for s in (0, 1, 2):
            cj = [id[max(0, i*m-s):(i+1)*m+s, max(0, j*m-s):(j+1)*m+s].ravel() for i in range(q) for j in range(q)]
            M1 = schwarz(A, cj)
            # coarse space: bilinear interpolation from the interior corners of the subdomains
            t = np.arange(1, n+1)[:, None]/(m) ; c = np.arange(1, q)[None, :] if q > 1 else None
            H = m*(n+1)/n if False else (n+1)/q
            B = np.maximum(0, 1 - abs(np.arange(1, n+1)[:, None] - H*np.arange(1, q)[None, :])/H)
            W = np.kron(B, B); E = np.linalg.inv(W.T @ A @ W)
            M2 = lambda r: M1(r) + W @ (E @ (W.T @ r))
            res.append((s, pcg(P, M1, b, 0*b, 1e-6, 999)[1], pcg(P, M2, b, 0*b, 1e-6, 999)[1]))
        print("  subdomains", q*q, "(overlap, without coarse grid, with):", res, flush=True)
    p5s(); p5f()
    print("FGMRES, Poisson cube n=20, with inner CG")
    A = poisson3d(20); P = lambda z: A @ z; b = np.random.default_rng(6).standard_normal(8000)
    for tol in (.5, .1, .01):
        c = []
        def R(q, k):
            z, i = conjgrad(P, q, 0*q, tol, 999); c.append(i); return z
        x, h = fgmres(P, R, b, 60, 1e-6); print("  inner tol", tol, "outer", len(h)-1, "inner", sum(c), f"{nm(b-A@x)/nm(b):.1e}", flush=True)
        # ordinary CG with the same variable preconditioner
        print("     pcg with it:", pcg(P, lambda r: conjgrad(P, r, 0*r, tol, 999)[0], b, 0*b, 1e-6, 60)[1])


if __name__ == "__main__":
    import sys
    if "5" not in sys.argv[1:]: chap4()
    if "4" not in sys.argv[1:]: chap5()
