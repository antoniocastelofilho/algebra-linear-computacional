"""Reproduces the numbers of Chapter 6 of volume 4.
Usage: python3 chap6_examples.py [6a 6b 6c 6d 6e 6f 6g 6h 6i 6j]"""
import sys
import time
import warnings
import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from best_time import best_time
from cube_mesh import cube_mesh
from cg_amg import cg_amg
from count_eigenvalues import count_eigenvalues
from sparse_factor import sparse_factor
g = np.random.default_rng(0); nm = np.linalg.norm


def timed(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k); return time.perf_counter() - t, r


def jumps(m, d=3, blocks=4):
    c = 10.**(4*g.integers(0, 2, (blocks,)*d))
    for e in range(d): c = np.repeat(c, -(-m//blocks), e)
    return cube_mesh((m,)*d, c[(slice(m),)*d])


def conv(m, eps):   # -eps lap u + (1, .5).grad u, upwind, times h^2
    h = 1/(m+1); I = sp.eye_array(m); U = sp.diags_array([np.ones(m), -np.ones(m-1)], offsets=[0, -1])
    return sp.csr_array(eps*cube_mesh((m, m)) + h*sp.kron(I, U) + .5*h*sp.kron(U, I))


def p6a():
    print("6a defaults of the functions"); A = jumps(30); n = A.shape[0]; x = np.ones(n); b = A @ x; D = sp.diags_array(1/A.diagonal())
    for label, k in (("cg default", {}), ("cg rtol 1e-10", dict(rtol=1e-10)), ("cg maxiter=50", dict(maxiter=50))):
        c = []; z, info = ssl.cg(A, b, M=D, callback=c.append, **k); print("  ", label, "steps", len(c), "info", info, "residual", f"{nm(b-A@z)/nm(b):.0e} error {nm(z-x)/nm(x):.0e}")
    c = []; z, info = ssl.cg(A, b, M=sp.diags_array(A.diagonal()), callback=c.append, maxiter=2000); print("   M replaced by the inverse: steps", len(c), "info", info, "error", nm(z-x)/nm(x))
    B = conv(60, .01); b = B @ np.ones(3600)
    for rs in (20, 60, 200):
        c = []; z, info = ssl.gmres(B, b, rtol=1e-8, restart=rs, maxiter=3000//rs, callback=c.append, callback_type="pr_norm"); print("   gmres restart", rs, "steps", len(c), "info", info, f"residual {nm(b-B@z)/nm(b):.0e}")


def ilu(A, tol, f, sym=False):
    op = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)) if sym else {}
    F = ssl.spilu(A.tocsc(), drop_tol=tol, fill_factor=f, **op); return ssl.LinearOperator(A.shape, F.solve), (F.L.nnz + F.U.nnz)/A.nnz


def run(A, b, M, met=ssl.cg, **k):
    c = []; t, (x, info) = timed(met, A, b, M=M, callback=c.append, **{**dict(rtol=1e-8, maxiter=3000), **k}); return len(c), round(t, 2), f"{nm(b-A@x)/nm(b):.0e}", info


def p6b():
    print("6b preconditioners, mesh 50^3: setup; steps, time, residual, info")
    for name, A in (("c = 1", cube_mesh((50,)*3)), ("jumps", jumps(50))):
        b = g.random(A.shape[0]); print("  ", name); print("      none", run(A, b, None)); print("      diagonal", run(A, b, sp.diags_array(1/A.diagonal())))
        t, (M, r) = timed(ilu, A, 1e-3, 5); print("      ilu", round(t, 2), "fill", round(r, 1), "cg", run(A, b, M, maxiter=300), "bicgstab", run(A, b, M, ssl.bicgstab, maxiter=300))
        t, (M, r) = timed(ilu, A, 1e-3, 5, True); print("      symmetric ilu", round(t, 2), "fill", round(r, 1), "cg", run(A, b, M, maxiter=300), flush=True)
        t, h = timed(pyamg.smoothed_aggregation_solver, A.tocsr()); print("      aggregation", round(t, 2), "complex.", round(h.operator_complexity(), 2), run(A, b, h.aspreconditioner()))
        t, h = timed(pyamg.ruge_stuben_solver, A.tocsr()); print("      classical", round(t, 2), "complex.", round(h.operator_complexity(), 2), run(A, b, h.aspreconditioner()))
        t, F = timed(sparse_factor, A); print("      cholmod", round(t, 2), round(timed(F, b)[0], 3), flush=True)


def p6c():
    print("6c direct x iterative: n, cholmod (factor+solve), cg_amg (everything), steps")
    for shapes in ([(m, m) for m in (250, 500, 1000)], [(m,)*3 for m in (20, 40, 63, 80, 100)]):
        for f in shapes:
            A = cube_mesh(f); b = g.random(A.shape[0]); td = round(timed(lambda: sparse_factor(A)(b))[0], 2) if f[0] != 100 else None; ti, r = timed(cg_amg, A, b); print("  ", f, A.shape[0], "direct", td, "cg_amg", round(ti, 2), r[1], f"{r[2]:.0e}", flush=True)


def p6d():
    print("6d convection, 200 x 200, upwind: gmres(30) and bicgstab with ilu; direct"); m = 200
    for eps in (1., .01, .0001):
        A = conv(m, eps); b = np.ones(m*m); t, (M, r) = timed(ilu, A, 1e-3, 10); print("   eps", eps, "ilu", round(t, 2), round(r, 1), "bicgstab", run(A, b, M, ssl.bicgstab), "gmres", run(A, b, M, ssl.gmres, restart=30, callback_type="pr_norm"), "no prec. bicgstab", run(A, b, None, ssl.bicgstab), "splu", round(timed(lambda: ssl.splu(A.tocsc()).solve(b))[0], 2), flush=True)


def p6i():
    print("6i options of ilu, convection 200 x 200, eps = 1: setup, fill-in, bicgstab"); m = 200; A = conv(m, 1.); b = np.ones(m*m)
    for tol, f in ((1e-1, 10), (1e-2, 10), (1e-3, 10), (1e-4, 10), (1e-4, 30), (1e-4, 3)):
        t, (M, r) = timed(ilu, A, tol, f); print("   drop_tol", tol, "fill_factor", f, round(t, 2), round(r, 1), run(A, b, M, ssl.bicgstab), flush=True)


def p6e():
    print("6e the 6 smallest eigenvalues: SA; inversion with sigma=0; lobpcg + AMG")
    for f in ((200, 200), (40, 40, 40)):
        A = cube_mesh(f); n = A.shape[0]; ex = np.sort(sum(np.meshgrid(*[2 - 2*np.cos(np.pi*np.arange(1, 9)/(m+1)) for m in f])).ravel())[:6]
        for name, k in (("SA", dict(which="SA")), ("sigma=0", dict(sigma=0, which="LM"))):
            try: t, w = timed(ssl.eigsh, A.tocsc(), 6, return_eigenvectors=False, **k); print("  ", f, name, round(t, 2), "rel. error", f"{abs(np.sort(w)/ex-1).max():.0e}", flush=True)
            except Exception as e: print("  ", f, name, type(e).__name__, str(e)[:90], flush=True)
        F = sparse_factor(A); t, w = timed(lambda: ssl.eigsh(A.tocsc(), 6, sigma=0, return_eigenvectors=False, OPinv=ssl.LinearOperator((n, n), timed(sparse_factor, A)[1]))); print("  ", f, "sigma=0 with cholmod", round(t, 2), f"{abs(np.sort(w)/ex-1).max():.0e}")
        def lob(): M = pyamg.smoothed_aggregation_solver(A).aspreconditioner(); return ssl.lobpcg(A, g.random((n, 8)), M=M, tol=1e-8*8, largest=False, maxiter=60, retLambdaHistory=True)
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); t, r = timed(lob)
        print("  ", f, "lobpcg", round(t, 2), "steps", len(r[2]), f"{abs(np.sort(r[0])[:6]/ex-1).max():.0e}", "exact", ex[:4])


def p6f():
    print("6f lost eigenvalues"); A = cube_mesh((100, 100)); ex = np.sort((lambda l: l[:, None] + l)(2 - 2*np.cos(np.pi*np.arange(1, 101)/101)).ravel())
    s = 0.5*(ex[19] + ex[20]) if ex[20] - ex[19] > 1e-9 else .5*(ex[20] + ex[21]); print("   count", count_eigenvalues(A, s), "exact", (ex < s).sum(), "time", round(timed(count_eigenvalues, A, s)[0], 3))
    for tol in (0, 1e-2): w = np.sort(ssl.eigsh(A.tocsc(), 10, sigma=0, tol=tol, return_eigenvectors=False)); print("   tol", tol, "error", abs(w/ex[:10]-1).max(), "less than the largest:", count_eigenvalues(A, w[-1]*1.0001))
    B = sp.csc_array(sp.block_diag([A, A, A])); w = np.sort(ssl.eigsh(B, 4, sigma=0, tol=1e-3, return_eigenvectors=False)); print("   three copies", w, "exact", np.repeat(ex, 3)[:6], "counted", count_eigenvalues(B, w[-1]*1.0001))


def p6g():
    print("6g svds: sparse matrix 100000 x 20000"); A = sp.random_array((100000, 20000), density=5e-4, rng=g, format="csr"); u, v = g.random((100000, 5)), g.random((5, 20000)); print("   nnz", A.nnz)
    for s in ("arpack", "lobpcg"): t, r = timed(ssl.svds, A, 10, solver=s, return_singular_vectors=False); print("  ", s, round(t, 2), np.sort(r)[::-1][:4])
    t, r = timed(ssl.svds, A, 10); U, S, V = r; print("   with vectors", round(t, 2), "residual", nm(A @ V.T - U*S)/S.max())


def p6h():
    print("6h without assembling the matrix, 100^3"); m = 100; A = cube_mesh((m,)*3); n = m**3; x = g.random(n)
    def prod(x): X = np.pad(x.reshape(m, m, m), 1); return (6*X[1:-1, 1:-1, 1:-1] - X[2:, 1:-1, 1:-1] - X[:-2, 1:-1, 1:-1] - X[1:-1, 2:, 1:-1] - X[1:-1, :-2, 1:-1] - X[1:-1, 1:-1, 2:] - X[1:-1, 1:-1, :-2]).ravel()
    print("   diff", nm(prod(x)-A@x), "csr", round(best_time(lambda: A @ x)*1e3, 1), "ms; slices", round(best_time(prod, x)*1e3, 1), "ms; csr memory MB", round((A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)/1e6))


def p6j():
    print("6j bicgstab without preconditioner, with the last digit of b changed: true residual/info")
    for eps in (3e-3, 1e-4):
        A = conv(200, eps); L = []
        for k in range(8): b = 1 + (k > 0)*2.2e-16*g.integers(-1, 2, 40000); x, i = ssl.bicgstab(A, b, rtol=1e-8, maxiter=5000); L.append(f"{nm(b - A @ x)/nm(b):.0e}/{i}")
        print("  ", eps, L)


if __name__ == "__main__":
    for name in sys.argv[1:]: globals()["p" + name]()
