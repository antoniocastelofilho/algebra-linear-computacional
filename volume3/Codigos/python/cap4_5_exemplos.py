"""Reproduz os números dos capítulos 4 e 5 do volume 3."""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from metodos_iterativos import *
nm = np.linalg.norm


def conveccao3d(n, gama):
    """Poisson no cubo mais transporte em uma direção."""
    I = sp.identity(n)
    C = sp.diags([-gama, gama], [-1, 1], shape=(n, n))
    return sp.csr_matrix(poisson3d(n) + sp.kron(C, sp.kron(I, I)))


def difusao3d(k):
    """-div(k grad u) no cubo, k por célula, média harmônica nas faces."""
    n = k.shape[0]; N = n**3; id = np.arange(N).reshape(n, n, n)
    A = sp.csr_matrix((N, N)); d = np.zeros((n, n, n))
    for e in range(3):
        a = np.moveaxis(k, e, 0); i = np.moveaxis(id, e, 0); D = np.moveaxis(d, e, 0)
        c = 2*a[1:]*a[:-1]/(a[1:]+a[:-1]); p, q = i[1:].ravel(), i[:-1].ravel()
        B = sp.coo_matrix((-c.ravel(), (p, q)), shape=(N, N)); A = A + B + B.T
        D[1:] += c; D[:-1] += c; D[0] += a[0]; D[-1] += a[-1]
    return sp.csr_matrix(A + sp.diags(d.ravel()))


def fatora(A, omega=None, modificada=False):
    """M = (E+L) E^{-1} (E+U): SSOR (com omega) ou LU incompleta sem
    preenchimento, para matrizes cujo grafo não tem triângulos."""
    A = sp.csr_matrix(A); A.sort_indices(); L, U = sp.tril(A, -1, "csr"), sp.triu(A, 1, "csr")
    n = A.shape[0]; d = A.diagonal(); esc = 1.0
    if omega:
        d, esc = d/omega, (2-omega)/1.0
        esc = 2-omega
    else:
        p, c, v = L.indptr, L.indices, L.data; At = sp.csc_matrix(U); At.sort_indices()
        q, w = At.indptr, At.data
        su = np.asarray(U.sum(axis=1)).ravel()
        d = d.tolist(); c = c.tolist(); v = v.tolist(); w = w.tolist(); su = su.tolist()
        for i in range(n):
            s = d[i]
            for k in range(p[i], p[i+1]):
                j = c[k]; s -= v[k]*(su[j] if modificada else w[k])/d[j]
            d[i] = s
        d = np.array(d)
    opt = dict(permc_spec="NATURAL", diag_pivot_thresh=0.0)
    F1 = splu(sp.csc_matrix(L + sp.diags(d)), **opt); F2 = splu(sp.csc_matrix(U + sp.diags(d)).T.tocsc(), **opt)
    return lambda r: esc*F2.solve(d*F1.solve(r), "T")


def reinicia(P, b, m, tol, maxp):
    x, h = gmres_m(P, b, 0*b, m, tol, maxp)
    return x, len(h) - 1


def stokes(n):
    """Escoamento lento no quadrado fechado, n x n células: pressões nos
    centros, velocidades nas arestas interiores. Devolve A e B, com K = [A B'; B 0]."""
    I, J = sp.identity(n), sp.identity(n-1)
    T = lambda m: sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(m, m))
    Tw = T(n) + sp.diags(np.r_[1., np.zeros(n-2), 1.])      # parede a meia célula
    G = sp.diags([1., -1.], [0, -1], shape=(n, n-1))
    A = sp.block_diag([sp.kron(Tw, J) + sp.kron(I, T(n-1)), sp.kron(T(n-1), I) + sp.kron(J, Tw)])
    return sp.csr_matrix(A), sp.csr_matrix(sp.hstack([sp.kron(I, G), sp.kron(G, I)]))


def p5s(ns=(16, 32, 64, 128)):
    print("Stokes, tol 1e-6: n, ordem, autovalores de S, passos do MINRES sem M, IC(0), AMG clássico e A exata no bloco de A")
    for n in ns:
        A, B = stokes(n); N = A.shape[0]; K = sp.csr_matrix(sp.bmat([[A, B.T], [B, None]])); P = lambda z: K @ z
        b = np.r_[np.random.default_rng(9).standard_normal(N), np.zeros(n*n)]
        F = splu(sp.csc_matrix(A)); C = fatora(A); H = hierarquia(A, interp_rs, 50)
        e = np.linalg.eigvalsh(B @ F.solve(B.T.toarray())) if n < 64 else np.zeros(2)
        blocos = (lambda r: r, C, lambda r: ciclo(H, r, 0*r, 1, 1, 2/3), F.solve)
        k = [minres_prec(P, lambda r: np.r_[M(r[:N]), r[N:]], b, 1e-6, 5000)[1] for M in blocos]
        print("  ", n, K.shape[0], e[[1, -1]].round(3), k, flush=True)


def p5f(n=20, tol=1e-6):
    print("GC com precondicionador variável: eta, passos com o beta usual e com o flexível")
    A = poisson3d(n); b = np.random.default_rng(6).standard_normal(n**3); P = lambda z: A @ z
    for eta in (.5, .1, .01):
        k = []
        for flex in (False, True):
            r = b.copy(); z = gradconj(P, r, 0*r, eta, 999)[0]; p = z; rz = r @ z; j = 0
            while j < 100:
                j += 1; q = P(p); novo = r - rz/(p @ q)*q
                if np.linalg.norm(novo) <= tol*np.linalg.norm(b): break
                z = gradconj(P, novo, 0*r, eta, 999)[0]
                beta = z @ (novo - r*flex)/rz; r = novo; rz = r @ z; p = z + beta*p
            k.append(j)
        print("  ", eta, k, flush=True)


def cap4():
    n = 20; N = n**3; g = np.random.default_rng(5); b = g.standard_normal(N); K = poisson3d(n)
    j = np.arange(1, n+1); l = 4*np.sin(j*np.pi/(2*(n+1)))**2
    lam = np.sort((l[:, None, None] + l[None, :, None] + l[None, None, :]).ravel())
    print("MINRES, Poisson - sigma I, n=20")
    for s in (0., .1, .5, 1.):
        A = K - s*sp.identity(N); e = lam - s
        print(f"  sigma={s} negativos={sum(e<0)} min|l|={min(abs(e)):.1e} minres={minres(lambda z: A@z, b, 1e-6, 9999)[1]}", flush=True)
    print("Convecção-difusão, n=20, produtos")
    for gm in (0., .2, .8, 5.):
        A = conveccao3d(n, gm); P = lambda z: A @ z
        print("  gama", gm, "GMRES", len(gmres(P, b, 0*b, 250, 1e-6)[1])-1, [(m, reinicia(P, b, m, 1e-6, 3000)[1]) for m in (5, 10, 30)],
              "BiCGSTAB", 2*bicgstab(P, b, 0*b, 1e-6, 1500)[1], flush=True)


def cap5():
    print("Precondicionadores, Poisson cubo, b aleatório, tol 1e-6")
    for n in (10, 20, 40, 80):
        A = poisson3d(n); g = np.random.default_rng(6); b = g.standard_normal(n**3); P = lambda z: A @ z
        mu = 2*np.sin(np.pi/(2*(n+1)))**2; w = 2 - 2*np.sqrt(mu)
        out = [gradconj(P, b, 0*b, 1e-6, 9999)[1]]
        for a in (dict(omega=1.0), dict(omega=w), {}, dict(modificada=True)):
            out.append(gradprec(P, fatora(A, **a), b, 0*b, 1e-6, 9999)[1])
        print(f"  n={n} CG, SSOR(1), SSOR({w:.3f}), IC(0), MIC(0):", out, flush=True)
    print("Coeficiente descontínuo n=20")
    n = 20; b = np.random.default_rng(7).standard_normal(n**3)
    for c in (1, 1e2, 1e4, 1e6):
        k = np.ones((n, n, n)); k[5:15, 5:15, 5:15] = c
        A = difusao3d(k); P = lambda z: A @ z; d = A.diagonal()
        print("  salto", c, gradconj(P, b, 0*b, 1e-8, 9999)[1], gradprec(P, lambda r: r/d, b, 0*b, 1e-8, 9999)[1], gradprec(P, fatora(A), b, 0*b, 1e-8, 9999)[1], flush=True)
    print("ILU(0) em convecção-difusão, n=20: produtos de GMRES, GMRES(10), BiCGSTAB (precond. à direita)")
    for gm in (0., .2, .8, 5.):
        A = conveccao3d(n, gm); R = fatora(A); P = lambda z: A @ R(z)
        print("  gama", gm, len(gmres(P, b, 0*b, 250, 1e-6)[1])-1, reinicia(P, b, 10, 1e-6, 3000)[1], 2*bicgstab(P, b, 0*b, 1e-6, 1500)[1], flush=True)
    print("Schwarz, Poisson no quadrado 48x48")
    n = 48; T = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n)); I = sp.identity(n)
    A = (sp.kron(I, T) + sp.kron(T, I)).toarray(); S = sp.csr_matrix(A); P = lambda z: S @ z
    b = np.random.default_rng(8).standard_normal(n*n); id = np.arange(n*n).reshape(n, n)
    print("  CG", gradconj(P, b, 0*b, 1e-6, 999)[1])
    for q in (2, 4, 8):
        m = n//q; res = []
        for s in (0, 1, 2):
            cj = [id[max(0, i*m-s):(i+1)*m+s, max(0, j*m-s):(j+1)*m+s].ravel() for i in range(q) for j in range(q)]
            M1 = schwarz(A, cj)
            # espaço grosso: interpolação bilinear a partir dos cantos interiores dos subdomínios
            t = np.arange(1, n+1)[:, None]/(m) ; c = np.arange(1, q)[None, :] if q > 1 else None
            H = m*(n+1)/n if False else (n+1)/q
            B = np.maximum(0, 1 - abs(np.arange(1, n+1)[:, None] - H*np.arange(1, q)[None, :])/H)
            W = np.kron(B, B); E = np.linalg.inv(W.T @ A @ W)
            M2 = lambda r: M1(r) + W @ (E @ (W.T @ r))
            res.append((s, gradprec(P, M1, b, 0*b, 1e-6, 999)[1], gradprec(P, M2, b, 0*b, 1e-6, 999)[1]))
        print("  subdomínios", q*q, "(sobreposição, sem malha grossa, com):", res, flush=True)
    p5s(); p5f()
    print("FGMRES, Poisson cubo n=20, com GC interno")
    A = poisson3d(20); P = lambda z: A @ z; b = np.random.default_rng(6).standard_normal(8000)
    for tol in (.5, .1, .01):
        c = []
        def R(q, k):
            z, i = gradconj(P, q, 0*q, tol, 999); c.append(i); return z
        x, h = fgmres(P, R, b, 60, 1e-6); print("  tol interna", tol, "externos", len(h)-1, "internos", sum(c), f"{nm(b-A@x)/nm(b):.1e}", flush=True)
        # GC comum com o mesmo precondicionador variável
        print("     gradprec com ele:", gradprec(P, lambda r: gradconj(P, r, 0*r, tol, 999)[0], b, 0*b, 1e-6, 60)[1])


if __name__ == "__main__":
    import sys
    if "5" not in sys.argv[1:]: cap4()
    if "4" not in sys.argv[1:]: cap5()
