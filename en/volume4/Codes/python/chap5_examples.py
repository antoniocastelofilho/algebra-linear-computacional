"""Reproduces the numbers of Chapter 5 of volume 4.
Usage: python3 chap5_examples.py [5a 5b 5c 5d 5e 5f 5g 5h 5i 5j 5k]"""
import sys
import time
import numpy as np
try: from petsc4py import PETSc   # starts MPI, if the installed MUMPS depends on it
except ImportError: pass
import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from best_time import best_time
from cube_mesh import cube_mesh
g = np.random.default_rng(0); nm = np.linalg.norm


def timed(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k); return time.perf_counter() - t, r


def err(A, x, b):
    m = lambda v: abs(v).max(); return f"{m(b - A @ x)/(ssl.norm(A, np.inf)*m(x) + m(b)):.0e}"


def p5a():
    n = 200; print("5a assembly, n =", n*n)
    t, A = timed(cube_mesh, (n, n)); print("   COO all at once", round(t, 4), "nnz", A.nnz)
    C = A.tocoo(); r, c = C.coords
    L = sp.lil_array(A.shape)
    def by_entry(M, m):
        for a, b, v in zip(r[:m].tolist(), c[:m].tolist(), C.data[:m].tolist()): M[a, b] = v
    t, _ = timed(by_entry, L, C.nnz); print("   LIL, entry by entry", round(t, 3), "+ conversion", round(timed(L.tocsr)[0], 3))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); M = sp.csr_array(A.shape); t, _ = timed(by_entry, M, 20000); print("   CSR, only the first 20000 entries", round(t, 2), "all ~", round(t*(C.nnz/20000)**2, 0))
    t, _ = timed(lambda: A.toarray()[:5, :5]) if n < 120 else (0, 0)


def p5b():
    n = 1000; A = cube_mesh((n, n)); x = g.random(n*n); print("5b product, n =", n*n, "nnz", A.nnz)
    for f in ("csr", "csc", "coo", "bsr", "dia"): B = A.asformat(f); print("  ", f, round(best_time(lambda: B @ x)*1e3, 2), "ms;", "Gflop/s", round(2*A.nnz/best_time(lambda: B @ x)/1e9, 2))
    p = g.permutation(n*n); B = A[p][:, p].tocsr(); print("   csr with random numbering", round(best_time(lambda: B @ x)*1e3, 2), "ms"); print("   row of csr", best_time(lambda: A[[5]]), "column of csr", best_time(lambda: A[:, [5]]), "memory MB", (A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)/1e6)


def chol(A, order, mode="auto"):
    from sksparse.cholmod import cho_factor
    return timed(cho_factor, A.tocsc(), order=order, supernodal_mode=mode)


def p5c():
    print("5c orderings, CHOLMOD: nnz(L)/1e6, Tflop, total time")
    from sksparse.cholmod import symbfact
    for shape in ((300, 300), (30, 30, 30), (50, 50, 50)):
        A = cube_mesh(shape)
        for o in ("natural", "amd", "metis"):
            if o == "natural" and shape[-1] == 50: continue
            t, F = chol(A, o); p = F.get_perm(); c = np.asarray(symbfact(A.tocsc()[p][:, p])[0] if isinstance(symbfact(A.tocsc()[p][:, p]), tuple) else symbfact(A.tocsc()[p][:, p]).count)
            print("  ", shape, o, "nnz(L)", round(c.sum()/1e6, 2), "x nnz(A)", round(c.sum()/A.nnz, 1), "Gflop", round((c.astype(float)**2).sum()/1e9, 2), "time", round(t, 3), flush=True)


def p5d():
    print("5d programs: time to factor, to solve, nnz(L+U)/1e6, backward error")
    import mumps
    from sksparse.umfpack import umf_factor
    for shape in ((500, 500), (40, 40, 40)):
        A = cube_mesh(shape).tocsc(); b = g.random(A.shape[0]); print("  ", shape, "n", A.shape[0], "nnz", A.nnz)
        def show(name, t, res, z): ts, x = timed(res, b); print("     ", name, "factor", round(t, 2), "solve", round(ts, 3), "nnz", z, "eta", err(A, x, b), flush=True)
        if len(shape) == 2 or shape[0] <= 40: t, F = timed(ssl.splu, A); show("splu default", t, F.solve, round((F.L.nnz + F.U.nnz)/1e6, 1))
        t, F = timed(ssl.splu, A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); show("splu symmetric", t, F.solve, round((F.L.nnz + F.U.nnz)/1e6, 1))
        t, F = timed(umf_factor, A); show("umfpack", t, F.solve, "")
        t, F = chol(A, "default"); show("cholmod default", t, F.solve, round(F.nnz/1e6, 1))
        t, F = chol(A, "metis"); show("cholmod metis", t, F.solve, round(F.nnz/1e6, 1))
        def mum():
            c = mumps.Context(); c.set_matrix(A.tocoo(), symmetric=True); c.factor(); return c
        t, F = timed(mum); show("mumps sym.", t, F.solve, F.factor_stats)


def p5e():
    print("5e growth, CHOLMOD with metis: n, nnz(L)/1e6, MB, factor, solve")
    for shapes in ([(m, m) for m in (125, 250, 500, 1000)], [(m, m, m) for m in (16, 25, 40, 63, 80)]):
        for shape in shapes:
            A = cube_mesh(shape).tocsc(); b = g.random(A.shape[0]); t, F = chol(A, "metis"); ts, x = timed(F.solve, b)
            print("  ", shape, A.shape[0], round(F.nnz/1e6, 1), "MB", round(F.nnz*8/1e6), "factor", round(t, 2), "solve", round(ts, 3), "nnz(L)/n", round(F.nnz/A.shape[0]), flush=True); del F


def p5f():
    from sksparse.cholmod import cho_factor
    A = cube_mesh((50, 50, 50)).tocsc(); n = A.shape[0]; print("5f stages, mesh 50^3")
    t, F = chol(A, "metis"); print("   analysis + factorization", round(t, 3)); B = A + 2.*sp.eye_array(n, format="csc")
    t, _ = timed(F.factorize, B); print("   another matrix with the same pattern", round(t, 3)); b = g.random(n); X = g.random((n, 50))
    print("   one right-hand side", round(best_time(F.solve, b), 4), "50 at once", round(best_time(F.solve, X, repeat=2), 3), "eta", err(B, F.solve(b), b))


def p5g():
    print("5g pivoting: the 150 x 150 mesh with the diagonal multiplied by 10^(-t), t random in [0, 14]")
    A = cube_mesh((150, 150)).tolil(); n = A.shape[0]; A.setdiag(4*10.**-g.uniform(0, 14, n)); A = A.tocsc(); x = np.ones(n); b = A @ x
    for lim in (1., .1, .001, 0.):
        t, F = timed(ssl.splu, A, diag_pivot_thresh=lim); z = F.solve(b); r = z + F.solve(b - A @ z); print("   threshold", lim, "time", round(t, 2), "nnz", F.L.nnz + F.U.nnz, "eta", err(A, z, b), "error", f"{abs(z-1).max():.0e}", "eta with one refinement", err(A, r, b), "error", f"{abs(r-1).max():.0e}", flush=True)


def p5h():
    from sksparse.spqr import spqr_solve
    import scipy.linalg as sl
    m, n = 60000, 20000; k = 4; row = np.repeat(np.arange(m), k); first = g.integers(0, n, m); col = ((first[:, None] + g.integers(0, 30, (m, k))) % n).ravel()
    A = sp.coo_array((g.standard_normal(m*k), (row, col)), shape=(m, n)).tocsc(); A = A.tolil(); A[:, 1] = A[:, [0]].tocsr() + 1e-6*A[:, [1]].tocsr(); A = A.tocsc(); b = A @ np.ones(n); print("5h sparse least squares", A.shape, A.nnz)
    def grad(x): r = b - A @ x; return f"{nm(A.T @ r)/(ssl.norm(A)*nm(r)):.0e}"
    t, x = timed(spqr_solve, A, b); x = x[0] if isinstance(x, tuple) else x; print("   SPQR", round(t, 3), grad(x), "error", nm(x-1)/nm(np.ones(n)))
    t, F = chol((A.T @ A).tocsc(), "amd"); y = F.solve(A.T @ b); print("   normal eq. + CHOLMOD", round(t, 3), grad(y), "error", nm(y-1)/n**.5, "diff", nm(x-y)/nm(x))
    t, z = timed(ssl.lsmr, A, b, atol=1e-12, btol=1e-12, maxiter=5000); print("   LSMR", round(t, 3), z[2], "steps", grad(z[0]), "diff", nm(x-z[0])/nm(x))


def convec3(m, eps):   # -eps lap u + (1, .5, .25).grad u, upwind, times h^2
    h = 1/(m+1); I = sp.eye_array(m); D = sp.diags_array([-np.ones(m-1), np.ones(m)], offsets=[-1, 0]); K = lambda a, b, c: sp.kron(sp.kron(a, b), c)
    return sp.csc_array(eps*cube_mesh((m,)*3) + h*(K(D, I, I) + .5*K(I, D, I) + .25*K(I, I, D)))


def stokes(n):   # n x n cells, pressure at the center (the first is fixed), velocities on the edges, times h
    from scipy.sparse import eye_array as I, kron, diags_array as dg, block_diag, block_array, hstack
    def T(m, q): d = 2*np.ones(m); d[[0, -1]] = q; return dg([-np.ones(m-1), d, -np.ones(m-1)], offsets=[-1, 0, 1])
    D = dg([np.ones(n-1), -np.ones(n-1)], offsets=[0, -1], shape=(n, n-1))
    A = block_diag([kron(T(n, 3), I(n-1)) + kron(I(n), T(n-1, 2)), kron(T(n-1, 2), I(n)) + kron(I(n-1), T(n, 3))])
    B = -hstack([kron(I(n), D), kron(D, I(n))]).tocsr()[1:]
    return sp.csc_array(block_array([[A, B.T], [B, None]])), sp.csr_array(A)


def mum(A, sym, order="auto"):
    import mumps
    F = mumps.Context(); F.set_matrix(A, symmetric=sym); F.factor(ordering=order); i = F.mumps_instance.infog
    return F.solve, f"{i[29]/1e6:.1f}" + (f", {i[12]} negative pivots" if sym else "")


def compare(A, cases):
    from sksparse.umfpack import umf_factor
    def slu(): F = ssl.splu(A); return F.solve, f"{(F.L.nnz + F.U.nnz)/1e6:.1f}"
    def umf(): F = umf_factor(A); return F.solve, f"{F.nnz/1e6:.1f}"
    b = g.random(A.shape[0]); print("   order", A.shape[0], "nnz", A.nnz)
    for name, f in [("SuperLU", slu), ("UMFPACK", umf)] + cases:
        t, (s, z) = timed(f); ts, x = timed(s, b); print("     ", name, "factor", round(t, 2), "solve", round(ts, 3), "entries/1e6", z, "eta", err(A, x, b), flush=True)


def p5i():
    from chap6_examples import conv
    print("5i nonsymmetric: convection and diffusion, eps = 0.01")
    for A in (sp.csc_array(conv(400, 1e-2)), convec3(40, 1e-2)): compare(A, [("MUMPS", lambda: mum(A, False))])


def p5j():
    import pyamg
    n = 250; K, A = stokes(n); print("5j Stokes, pressures:", n*n - 1)
    compare(K, [("MUMPS LU", lambda: mum(K, False)), ("MUMPS LDLT, automatic ordering", lambda: mum(K, True)), ("MUMPS LDLT, METIS", lambda: mum(K, True, "metis")), ("MUMPS LDLT, AMD", lambda: mum(K, True, "amd"))])
    b = g.random(K.shape[0]); m = A.shape[0]; c = []
    def f(): P = pyamg.smoothed_aggregation_solver(A).aspreconditioner(); return ssl.minres(K, b, M=ssl.LinearOperator(K.shape, lambda v: np.r_[P @ v[:m], v[m:]]), rtol=1e-8, maxiter=2000, callback=c.append)[0]
    t, x = timed(f); print("      MINRES", round(t, 2), "s,", len(c), "steps, residual", f"{nm(b - K @ x)/nm(b):.0e}")


def p5k():
    A = cube_mesh((1000, 1000)).tocsc(); print("5k mesh 1000 x 1000, CHOLMOD by ordering")
    for o in ("default", "amd", "metis"): t, F = chol(A, o); print("     ", o, round(t, 2), "nnz(L)/1e6", round(F.nnz/1e6, 1), flush=True); del F


if __name__ == "__main__":
    for name in sys.argv[1:]: globals()["p" + name]()
