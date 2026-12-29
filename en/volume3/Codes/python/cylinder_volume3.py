"""Numbers and figures of the flow around the cylinder (Chapter 9).
Usage: python cylinder_volume3.py drag|stokes|schur|oseen|newton|result|figures [n ...]"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from cylinder_mesh import cylinder_mesh
from flow_p2 import p2_points, stokes_p2p1, p2_convection
from prec_minres import prec_minres
from gmres import gmres
from hierarchy import hierarchy
from interp_sa import interp_sa
from interp_rs import interp_rs
from cycle import cycle
from saddle_prec import saddle_prec
from schur_lsc import schur_lsc
from newton_picard import newton_picard
nm = np.linalg.norm


class Channel:
    """Mesh, matrices, and boundary conditions. The velocity u is a vector with the n horizontal components and the n vertical ones."""
    def __init__(s, n, nu=1e-3):
        s.P, s.T = cylinder_mesh(n); s.X, s.S = p2_points(s.P, s.T); s.nu = nu; x, y = s.X.T; s.n = len(x)
        s.L, s.B, s.M, s.Mp = stokes_p2p1(s.P, s.T, s.X, s.S)
        from collections import Counter
        E = np.sort(np.concatenate([s.S[:, [0, 1]], s.S[:, [1, 2]], s.S[:, [2, 0]]]), 1); m = np.concatenate([s.S[:, 3], s.S[:, 4], s.S[:, 5]])
        _, i, k = np.unique(m, return_index=True, return_counts=True); border = np.zeros(s.n, bool); i = i[k == 1]; border[E[i].ravel()] = True; border[m[i]] = True
        s.cil = np.flatnonzero(border & (np.hypot(x-.2, y-.2) < .06)); fixed = border & ((x < 1e-9) | (y < 1e-9) | (y > .41-1e-9)); fixed[s.cil] = True
        s.l1 = np.flatnonzero(~fixed); s.l = np.r_[s.l1, s.n+s.l1]
        s.g = np.zeros(2*s.n); e = np.flatnonzero(x < 1e-9); s.g[e] = 4*.3*y[e]*(.41-y[e])/.41**2
        s.Bl = sp.csr_matrix(s.B[:, s.l]); s.nl = len(s.l)

    def block(s, u=None, newton=False):
        """Matrix of the velocity, with all the points, and the right-hand side vector that it needs."""
        F = s.nu*s.L; r = np.zeros(2*s.n)
        if u is None: return sp.csr_matrix(sp.block_diag([F, F])), r
        C, G = p2_convection(s.P, s.T, s.S, u.reshape(2, -1).T); F = sp.csr_matrix(sp.block_diag([F+C, F+C]))
        return (sp.csr_matrix(F+G), G @ u) if newton else (F, r)

    def system(s, F, r):
        """Only with the free unknowns: K = [F B'; B 0] and the right-hand side."""
        Fl = sp.csr_matrix(F[s.l][:, s.l]); K = sp.csr_matrix(sp.bmat([[Fl, s.Bl.T], [s.Bl, None]]))
        return Fl, K, np.r_[(r - F @ s.g)[s.l], -(s.B @ s.g)]

    def full(s, z):
        u = s.g.copy(); u[s.l] = z[:s.nl]; return u, z[s.nl:]

    def residual(s, z):
        F, K, b = s.system(*s.block(s.full(z)[0])); return K @ z - b

    def forces(s, u, p):
        """Drag and lift coefficients, by the reactions at the points of the cylinder."""
        r = s.block(u)[0] @ u + s.B.T @ p; return -r[s.cil].sum()*500, -r[s.n+s.cil].sum()*500


def direct(K, b): return splu(sp.csc_matrix(K)).solve(b)


def navier(c, tol=1e-10, picard=0, solve=None, show=False):
    """Navier-Stokes starting from Stokes: Newton, with some Picard steps before, if requested. Returns z = (free u, p) and the residual norms."""
    z = direct(*c.system(*c.block())[1:])
    def matrix(z, newton): return c.system(*c.block(c.full(z)[0], newton))[:2] + (c.full(z)[0],)
    return newton_picard(c.residual, matrix, solve or (lambda J, r: direct(J[1], r)), z, picard, tol)


def drag(n):
    t = time.time(); c = Channel(n); z, h = navier(c); u, p = c.full(z); print('   residuals', ' '.join(f'{v/h[0]:.1e}' for v in h))
    ord_ = c.nl+len(c.P); a, b = [np.argmin(np.hypot(*(c.P-q).T)) for q in ((.15, .2), (.25, .2))]
    cd, cl = c.forces(u, p); print(f"n={n} order {ord_} cd={cd:.5f} cl={cl:.6f} dp={p[a]-p[b]:.6f} (ref. 5.57954 0.010619 0.117520) {time.time()-t:.1f} s")


def cycles(A, build, w=2/3, nu=1, min_size=200):
    H = hierarchy(sp.csr_matrix(A), build, min_size); return lambda r: cycle(H, r, 0*r, nu, 1, w)


def both(f, m):
    """Applies f to the two components of the velocity."""
    return lambda r: np.r_[f(r[:m]), f(r[m:])]


def stokes(n, tol=1e-8):
    c = Channel(n); F, K, b = c.system(*c.block()); m = len(c.l1); A1 = c.nu*c.L[c.l1][:, c.l1]
    d = c.Mp.diagonal()/c.nu; s = f"n={n} order {len(b)}: none {prec_minres(lambda z: K @ z, lambda r: r, b, tol, 6000)[1]}"
    da = F.diagonal(); f = splu(sp.csc_matrix(A1)).solve
    cases = [("diagonal", lambda r: r/da)] + [(name, both(cycles(A1, g), m)) for name, g in (("RS", interp_rs), ("SA", interp_sa))] + [("exact", both(f, m))]
    for name, A in cases:
        t = time.time(); x, k = prec_minres(lambda z: K @ z, lambda r: np.r_[A(r[:c.nl]), r[c.nl:]/d], b, tol, 6000); s += f"; {name} {k} ({time.time()-t:.1f} s, res {nm(b-K @ x)/nm(b):.0e})"
    t = time.time(); direct(K, b); print(s, f"; direct {time.time()-t:.1f} s", flush=True)


def precs(c, u, F, schur="LSC", vel="exact", pres="exact"):
    """M^{-1} for the matrix linearized at u; F is the Picard matrix."""
    m = len(c.l1); F1 = sp.csc_matrix(F[:m][:, :m]); md = c.M.diagonal()[c.l1]; md = np.r_[md, md]
    f = both(splu(F1).solve if vel == "exact" else cycles(F1, interp_rs, nu=2), m)
    if schur == "mass": S = splu(sp.csc_matrix(c.Mp/c.nu)).solve
    else: S = schur_lsc(F, c.Bl, md)
    return saddle_prec(f, S, c.Bl)


def iterate(c, K, b, M, tol, m=500):
    y, r = gmres(lambda v: K @ M(v), b, 0*b, m, tol); return M(y), len(r)-1


def oseen(n, nus=(1e-2, 1e-3, 5e-4), tol=1e-8):
    for nu in nus:
        c = Channel(n, nu); z, _ = navier(c); u = c.full(z)[0]; F, K, b = c.system(*c.block(u))
        t = c.X[c.S]; h = np.linalg.norm(c.P[c.T] - c.P[np.roll(c.T, 1, 1)], axis=2).max(1)/2; v = np.hypot(u[:c.n], u[c.n:])[c.S].max(1); pe = (v*h/2/nu).max()
        s = f"n={n} Re={.02/nu:.0f} Pe={pe:.1f} order {len(b)}:"
        for a, f in (("mass", "exact"), ("LSC", "exact"), ("LSC", "RS")):
            t = time.time(); M = precs(c, u, F, a, f); x, k = iterate(c, K, b, M, tol); s += f" {a}/{f} {k} ({time.time()-t:.1f} s, {nm(b-K @ x)/nm(b):.0e})"
        print(s, flush=True)


def newton(n, tols=(0, 1e-8, 1e-2), picard=0):
    c = Channel(n)
    for tol in tols:
        steps = []
        def solve(J, r):
            F, K, u = J; Fp = c.system(*c.block(u))[0]; x, k = iterate(c, K, r, precs(c, u, Fp, "LSC", "RS" if n > 8 else "exact"), tol); steps.append(k); return x
        t = time.time(); z, h = navier(c, 1e-8, picard, solve if tol else None); t = time.time()-t
        print(f"n={n} linear tol {tol}: {t:.1f} s; GMRES {steps} sum {sum(steps)}; residuals", " ".join(f"{v/h[0]:.1e}" for v in h), np.round(c.forces(*c.full(z)), 5), flush=True)


def schur(n):
    """Eigenvalues of S relative to the mass matrix of the pressure and to its diagonal."""
    from scipy.linalg import eigvalsh
    c = Channel(n); F = c.system(*c.block())[0]; S = c.Bl @ splu(sp.csc_matrix(F)).solve(c.Bl.T.toarray()); Mp = c.Mp.toarray()/c.nu; D = np.diag(np.diag(Mp))
    for name, Q in (("mass", Mp), ("diagonal", D)): w = eigvalsh(S, Q); print(f"n={n} {name}: {np.round(w[:4], 4)} ... {w[-1]:.3f}")
    w = eigvalsh(Mp, D); print("  diagonal -> mass", w[0], w[-1]); A = c.nu*c.L[c.l1][:, c.l1]; d = A.diagonal(); x = np.random.rand(len(d))
    for _ in range(300): x = A @ x/d; x /= nm(x)
    print("  Lambda(D^-1 A)", x @ (A @ x)/(x @ (d*x)))


def stream_function(c, u):
    """Stream function: grad psi = (-v, u), by least squares."""
    one = np.ones(c.n); Cx, Cy = [p2_convection(c.P, c.T, c.S, np.column_stack(a))[0] for a in ((one, 0*one), (0*one, one))]
    r = Cy.T @ u[:c.n] - Cx.T @ u[c.n:]; i = np.flatnonzero(c.X[:, 1] > 1e-9); q = np.zeros(c.n); q[i] = splu(sp.csc_matrix(c.L[i][:, i])).solve(r[i]); return q


def result(n):
    """Parts of the drag, comparison with Stokes, and length of the recirculation."""
    c = Channel(n); us, ps = c.full(direct(*c.system(*c.block())[1:])); r = c.nu*sp.block_diag([c.L, c.L]) @ us + c.B.T @ ps
    z, _ = navier(c); u, p = c.full(z); cd, cl = c.forces(u, p)
    v = np.flatnonzero(np.hypot(*(c.P-.2).T) < .0501); v = v[np.argsort(np.arctan2(*(c.P[v]-.2).T[::-1]))]; w = np.roll(v, -1); q = (p[v]+p[w])/2; d = c.P[w]-c.P[v]
    dp = -(q*d[:, 1]).sum()*500
    from matplotlib.tri import Triangulation, LinearTriInterpolator; S = c.S
    t2 = Triangulation(*c.X.T, np.concatenate([S[:, [0, 3, 5]], S[:, [3, 1, 4]], S[:, [5, 4, 2]], S[:, [3, 4, 5]]])); x = np.linspace(.26, .5, 2000); e = LinearTriInterpolator(t2, u[:c.n])(x, 0*x+.2); xr = x[np.flatnonzero(e > 0)[0]]
    print(f"n={n} cd={cd:.4f} pressure {dp:.4f} friction {cd-dp:.4f}; Stokes {-r[c.cil].sum()*500:.4f}; recirculation {xr-.25:.4f}; |u| max {np.hypot(u[:c.n], u[c.n:]).max():.3f}; p max {p[v].max():.4f} min {p[v].min():.4f}")


def figures(n):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.tri import Triangulation
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9})
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"); c = Channel(n); z, _ = navier(c); u, p = c.full(z); q = stream_function(c, u); S = c.S
    t2 = Triangulation(*c.X.T, np.concatenate([S[:, [0, 3, 5]], S[:, [3, 1, 4]], S[:, [5, 4, 2]], S[:, [3, 4, 5]]])); v = np.hypot(u[:c.n], u[c.n:]); q0 = q[c.cil].mean()
    fig = plt.figure(figsize=(6.3, 3.9), layout="constrained"); g = fig.add_gridspec(2, 2, height_ratios=[1, 1.75])
    a = fig.add_subplot(g[0, :]); m = a.tripcolor(t2, v, shading="gouraud", cmap="viridis", rasterized=True); a.tricontour(t2, q, 14, colors="w", linewidths=.4)
    a.set(aspect="equal", title="velocity (m/s)", xlabel="$x$ (m)", ylabel="$y$ (m)"); fig.colorbar(m, ax=a, format=fmt, pad=.01, ticks=[0, .1, .2, .3, .4])
    a = fig.add_subplot(g[1, 0]); d = Channel(8); a.triplot(*d.P.T, d.T, color="0.35", lw=.4); a.set(aspect="equal", xlim=(.08, .42), ylim=(.06, .34), title="mesh, $n=8$", xlabel="$x$ (m)", ylabel="$y$ (m)")
    b = fig.add_subplot(g[1, 1]); m = b.tripcolor(Triangulation(*c.P.T, c.T), p, shading="gouraud", cmap="cividis", rasterized=True, vmin=-.02, vmax=.14)
    b.tricontour(t2, q, sorted(q0 + s*k for s in (-1, 1) for k in (2e-5, 1e-4, 1e-3, 4e-3, 9e-3, 1.6e-2)), colors="w", linewidths=.6, linestyles="solid"); b.tricontour(t2, q, [q0], colors="#ff7f2a", linewidths=1)
    b.set(aspect="equal", xlim=(.08, .42), ylim=(.06, .34), title="pressure and streamlines", xlabel="$x$ (m)", yticks=[]); fig.colorbar(m, ax=b, format=fmt, pad=.02)
    for a in fig.axes[:3]: a.xaxis.set_major_formatter(fmt); a.yaxis.set_major_formatter(fmt)
    for a in (fig.axes): a.tick_params(labelsize=8)
    fig.savefig("../../Figures/cylinder.pdf", dpi=250)


if __name__ == "__main__":
    for n in map(int, sys.argv[2:]): globals()[sys.argv[1]](n)
