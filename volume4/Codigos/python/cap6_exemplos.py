"""Reproduz os números do capítulo 6 do volume 4.
Uso: python3 cap6_exemplos.py [6a 6b 6c 6d 6e 6f 6g 6h 6i 6j]"""
import sys
import time
import warnings
import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from mede import mede
from malha_cubo import malha_cubo
from cg_amg import cg_amg
from conta_autovalores import conta_autovalores
from fatora_esparsa import fatora_esparsa
g = np.random.default_rng(0); nm = np.linalg.norm


def cron(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k); return time.perf_counter() - t, r


def saltos(m, d=3, blocos=4):
    c = 10.**(4*g.integers(0, 2, (blocos,)*d))
    for e in range(d): c = np.repeat(c, -(-m//blocos), e)
    return malha_cubo((m,)*d, c[(slice(m),)*d])


def conv(m, eps):   # -eps lap u + (1, .5).grad u, contra o vento, vezes h^2
    h = 1/(m+1); I = sp.eye_array(m); U = sp.diags_array([np.ones(m), -np.ones(m-1)], offsets=[0, -1])
    return sp.csr_array(eps*malha_cubo((m, m)) + h*sp.kron(I, U) + .5*h*sp.kron(U, I))


def p6a():
    print("6a padrões das funções"); A = saltos(30); n = A.shape[0]; x = np.ones(n); b = A @ x; D = sp.diags_array(1/A.diagonal())
    for rot, k in (("cg padrão", {}), ("cg rtol 1e-10", dict(rtol=1e-10)), ("cg maxiter=50", dict(maxiter=50))):
        c = []; z, info = ssl.cg(A, b, M=D, callback=c.append, **k); print("  ", rot, "passos", len(c), "info", info, "resíduo", f"{nm(b-A@z)/nm(b):.0e} erro {nm(z-x)/nm(x):.0e}")
    c = []; z, info = ssl.cg(A, b, M=sp.diags_array(A.diagonal()), callback=c.append, maxiter=2000); print("   M trocada pela inversa: passos", len(c), "info", info, "erro", nm(z-x)/nm(x))
    B = conv(60, .01); b = B @ np.ones(3600)
    for rs in (20, 60, 200):
        c = []; z, info = ssl.gmres(B, b, rtol=1e-8, restart=rs, maxiter=3000//rs, callback=c.append, callback_type="pr_norm"); print("   gmres restart", rs, "passos", len(c), "info", info, f"resíduo {nm(b-B@z)/nm(b):.0e}")


def ilu(A, tol, f, sim=False):
    op = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)) if sim else {}
    F = ssl.spilu(A.tocsc(), drop_tol=tol, fill_factor=f, **op); return ssl.LinearOperator(A.shape, F.solve), (F.L.nnz + F.U.nnz)/A.nnz


def corre(A, b, M, met=ssl.cg, **k):
    c = []; t, (x, info) = cron(met, A, b, M=M, callback=c.append, **{**dict(rtol=1e-8, maxiter=3000), **k}); return len(c), round(t, 2), f"{nm(b-A@x)/nm(b):.0e}", info


def p6b():
    print("6b precondicionadores, malha 50^3: preparar; passos, tempo, resíduo, info")
    for nome, A in (("c = 1", malha_cubo((50,)*3)), ("saltos", saltos(50))):
        b = g.random(A.shape[0]); print("  ", nome); print("      nenhum", corre(A, b, None)); print("      diagonal", corre(A, b, sp.diags_array(1/A.diagonal())))
        t, (M, r) = cron(ilu, A, 1e-3, 5); print("      ilu", round(t, 2), "preench.", round(r, 1), "cg", corre(A, b, M, maxiter=300), "bicgstab", corre(A, b, M, ssl.bicgstab, maxiter=300))
        t, (M, r) = cron(ilu, A, 1e-3, 5, True); print("      ilu simétrica", round(t, 2), "preench.", round(r, 1), "cg", corre(A, b, M, maxiter=300), flush=True)
        t, h = cron(pyamg.smoothed_aggregation_solver, A.tocsr()); print("      agregação", round(t, 2), "complex.", round(h.operator_complexity(), 2), corre(A, b, h.aspreconditioner()))
        t, h = cron(pyamg.ruge_stuben_solver, A.tocsr()); print("      clássico", round(t, 2), "complex.", round(h.operator_complexity(), 2), corre(A, b, h.aspreconditioner()))
        t, F = cron(fatora_esparsa, A); print("      cholmod", round(t, 2), round(cron(F, b)[0], 3), flush=True)


def p6c():
    print("6c direto x iterativo: n, cholmod (fatorar+resolver), cg_amg (tudo), passos")
    for formas in ([(m, m) for m in (250, 500, 1000)], [(m,)*3 for m in (20, 40, 63, 80, 100)]):
        for f in formas:
            A = malha_cubo(f); b = g.random(A.shape[0]); td = round(cron(lambda: fatora_esparsa(A)(b))[0], 2) if f[0] != 100 else None; ti, r = cron(cg_amg, A, b); print("  ", f, A.shape[0], "direto", td, "cg_amg", round(ti, 2), r[1], f"{r[2]:.0e}", flush=True)


def p6d():
    print("6d convecção, 200 x 200, contra o vento: gmres(30) e bicgstab com ilu; direto"); m = 200
    for eps in (1., .01, .0001):
        A = conv(m, eps); b = np.ones(m*m); t, (M, r) = cron(ilu, A, 1e-3, 10); print("   eps", eps, "ilu", round(t, 2), round(r, 1), "bicgstab", corre(A, b, M, ssl.bicgstab), "gmres", corre(A, b, M, ssl.gmres, restart=30, callback_type="pr_norm"), "sem prec. bicgstab", corre(A, b, None, ssl.bicgstab), "splu", round(cron(lambda: ssl.splu(A.tocsc()).solve(b))[0], 2), flush=True)


def p6i():
    print("6i opções da ilu, convecção 200 x 200, eps = 1: preparar, preenchimento, bicgstab"); m = 200; A = conv(m, 1.); b = np.ones(m*m)
    for tol, f in ((1e-1, 10), (1e-2, 10), (1e-3, 10), (1e-4, 10), (1e-4, 30), (1e-4, 3)):
        t, (M, r) = cron(ilu, A, tol, f); print("   drop_tol", tol, "fill_factor", f, round(t, 2), round(r, 1), corre(A, b, M, ssl.bicgstab), flush=True)


def p6e():
    print("6e os 6 menores autovalores: SA; inversão com sigma=0; lobpcg + AMG")
    for f in ((200, 200), (40, 40, 40)):
        A = malha_cubo(f); n = A.shape[0]; ex = np.sort(sum(np.meshgrid(*[2 - 2*np.cos(np.pi*np.arange(1, 9)/(m+1)) for m in f])).ravel())[:6]
        for nome, k in (("SA", dict(which="SA")), ("sigma=0", dict(sigma=0, which="LM"))):
            try: t, w = cron(ssl.eigsh, A.tocsc(), 6, return_eigenvectors=False, **k); print("  ", f, nome, round(t, 2), "erro rel.", f"{abs(np.sort(w)/ex-1).max():.0e}", flush=True)
            except Exception as e: print("  ", f, nome, type(e).__name__, str(e)[:90], flush=True)
        F = fatora_esparsa(A); t, w = cron(lambda: ssl.eigsh(A.tocsc(), 6, sigma=0, return_eigenvectors=False, OPinv=ssl.LinearOperator((n, n), cron(fatora_esparsa, A)[1]))); print("  ", f, "sigma=0 com cholmod", round(t, 2), f"{abs(np.sort(w)/ex-1).max():.0e}")
        def lob(): M = pyamg.smoothed_aggregation_solver(A).aspreconditioner(); return ssl.lobpcg(A, g.random((n, 8)), M=M, tol=1e-8*8, largest=False, maxiter=60, retLambdaHistory=True)
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); t, r = cron(lob)
        print("  ", f, "lobpcg", round(t, 2), "passos", len(r[2]), f"{abs(np.sort(r[0])[:6]/ex-1).max():.0e}", "exatos", ex[:4])


def p6f():
    print("6f autovalores perdidos"); A = malha_cubo((100, 100)); ex = np.sort((lambda l: l[:, None] + l)(2 - 2*np.cos(np.pi*np.arange(1, 101)/101)).ravel())
    s = 0.5*(ex[19] + ex[20]) if ex[20] - ex[19] > 1e-9 else .5*(ex[20] + ex[21]); print("   conta", conta_autovalores(A, s), "exato", (ex < s).sum(), "tempo", round(cron(conta_autovalores, A, s)[0], 3))
    for tol in (0, 1e-2): w = np.sort(ssl.eigsh(A.tocsc(), 10, sigma=0, tol=tol, return_eigenvectors=False)); print("   tol", tol, "erro", abs(w/ex[:10]-1).max(), "menores que o maior:", conta_autovalores(A, w[-1]*1.0001))
    B = sp.csc_array(sp.block_diag([A, A, A])); w = np.sort(ssl.eigsh(B, 4, sigma=0, tol=1e-3, return_eigenvectors=False)); print("   três cópias", w, "exatos", np.repeat(ex, 3)[:6], "contados", conta_autovalores(B, w[-1]*1.0001))


def p6g():
    print("6g svds: matriz esparsa 100000 x 20000"); A = sp.random_array((100000, 20000), density=5e-4, rng=g, format="csr"); u, v = g.random((100000, 5)), g.random((5, 20000)); print("   nnz", A.nnz)
    for s in ("arpack", "lobpcg"): t, r = cron(ssl.svds, A, 10, solver=s, return_singular_vectors=False); print("  ", s, round(t, 2), np.sort(r)[::-1][:4])
    t, r = cron(ssl.svds, A, 10); U, S, V = r; print("   com vetores", round(t, 2), "resíduo", nm(A @ V.T - U*S)/S.max())


def p6h():
    print("6h sem montar a matriz, 100^3"); m = 100; A = malha_cubo((m,)*3); n = m**3; x = g.random(n)
    def prod(x): X = np.pad(x.reshape(m, m, m), 1); return (6*X[1:-1, 1:-1, 1:-1] - X[2:, 1:-1, 1:-1] - X[:-2, 1:-1, 1:-1] - X[1:-1, 2:, 1:-1] - X[1:-1, :-2, 1:-1] - X[1:-1, 1:-1, 2:] - X[1:-1, 1:-1, :-2]).ravel()
    print("   dif", nm(prod(x)-A@x), "csr", round(mede(lambda: A @ x)*1e3, 1), "ms; fatias", round(mede(prod, x)*1e3, 1), "ms; memória csr MB", round((A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)/1e6))


def p6j():
    print("6j bicgstab sem precondicionador, com o último algarismo de b alterado: resíduo verdadeiro/info")
    for eps in (3e-3, 1e-4):
        A = conv(200, eps); L = []
        for k in range(8): b = 1 + (k > 0)*2.2e-16*g.integers(-1, 2, 40000); x, i = ssl.bicgstab(A, b, rtol=1e-8, maxiter=5000); L.append(f"{nm(b - A @ x)/nm(b):.0e}/{i}")
        print("  ", eps, L)


if __name__ == "__main__":
    for nome in sys.argv[1:]: globals()["p" + nome]()
