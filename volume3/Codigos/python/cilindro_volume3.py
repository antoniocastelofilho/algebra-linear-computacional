"""Números e figuras do escoamento em torno do cilindro (Capítulo 9).
Uso: python cilindro_volume3.py arrasto|stokes|schur|oseen|newton|resultado|figuras [n ...]"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from malha_cilindro import malha_cilindro
from escoamento_p2 import pontos_p2, stokes_p2p1, conveccao_p2
from minres_prec import minres_prec
from gmres import gmres
from hierarquia import hierarquia
from interp_sa import interp_sa
from interp_rs import interp_rs
from ciclo import ciclo
from prec_sela import prec_sela
from schur_lsc import schur_lsc
from newton_picard import newton_picard
nm = np.linalg.norm


class Canal:
    """Malha, matrizes e condições de fronteira. A velocidade u é um vetor com as n componentes horizontais e as n verticais."""
    def __init__(s, n, nu=1e-3):
        s.P, s.T = malha_cilindro(n); s.X, s.S = pontos_p2(s.P, s.T); s.nu = nu; x, y = s.X.T; s.n = len(x)
        s.L, s.B, s.M, s.Mp = stokes_p2p1(s.P, s.T, s.X, s.S)
        from collections import Counter
        E = np.sort(np.concatenate([s.S[:, [0, 1]], s.S[:, [1, 2]], s.S[:, [2, 0]]]), 1); m = np.concatenate([s.S[:, 3], s.S[:, 4], s.S[:, 5]])
        _, i, k = np.unique(m, return_index=True, return_counts=True); bordo = np.zeros(s.n, bool); i = i[k == 1]; bordo[E[i].ravel()] = True; bordo[m[i]] = True
        s.cil = np.flatnonzero(bordo & (np.hypot(x-.2, y-.2) < .06)); fixo = bordo & ((x < 1e-9) | (y < 1e-9) | (y > .41-1e-9)); fixo[s.cil] = True
        s.l1 = np.flatnonzero(~fixo); s.l = np.r_[s.l1, s.n+s.l1]
        s.g = np.zeros(2*s.n); e = np.flatnonzero(x < 1e-9); s.g[e] = 4*.3*y[e]*(.41-y[e])/.41**2
        s.Bl = sp.csr_matrix(s.B[:, s.l]); s.nl = len(s.l)

    def bloco(s, u=None, newton=False):
        """Matriz da velocidade, com todos os pontos, e o vetor do segundo membro que ela pede."""
        F = s.nu*s.L; r = np.zeros(2*s.n)
        if u is None: return sp.csr_matrix(sp.block_diag([F, F])), r
        C, G = conveccao_p2(s.P, s.T, s.S, u.reshape(2, -1).T); F = sp.csr_matrix(sp.block_diag([F+C, F+C]))
        return (sp.csr_matrix(F+G), G @ u) if newton else (F, r)

    def sistema(s, F, r):
        """Só com as incógnitas livres: K = [F B'; B 0] e o segundo membro."""
        Fl = sp.csr_matrix(F[s.l][:, s.l]); K = sp.csr_matrix(sp.bmat([[Fl, s.Bl.T], [s.Bl, None]]))
        return Fl, K, np.r_[(r - F @ s.g)[s.l], -(s.B @ s.g)]

    def completa(s, z):
        u = s.g.copy(); u[s.l] = z[:s.nl]; return u, z[s.nl:]

    def residuo(s, z):
        F, K, b = s.sistema(*s.bloco(s.completa(z)[0])); return K @ z - b

    def forcas(s, u, p):
        """Coeficientes de arrasto e de sustentação, pelas reações nos pontos do cilindro."""
        r = s.bloco(u)[0] @ u + s.B.T @ p; return -r[s.cil].sum()*500, -r[s.n+s.cil].sum()*500


def direto(K, b): return splu(sp.csc_matrix(K)).solve(b)


def navier(c, tol=1e-10, picard=0, resolve=None, mostra=False):
    """Navier-Stokes a partir de Stokes: Newton, com alguns passos de Picard antes, se pedidos. Devolve z = (u livre, p) e as normas do resíduo."""
    z = direto(*c.sistema(*c.bloco())[1:])
    def matriz(z, newton): return c.sistema(*c.bloco(c.completa(z)[0], newton))[:2] + (c.completa(z)[0],)
    return newton_picard(c.residuo, matriz, resolve or (lambda J, r: direto(J[1], r)), z, picard, tol)


def arrasto(n):
    t = time.time(); c = Canal(n); z, h = navier(c); u, p = c.completa(z); print('   resíduos', ' '.join(f'{v/h[0]:.1e}' for v in h))
    ord_ = c.nl+len(c.P); a, b = [np.argmin(np.hypot(*(c.P-q).T)) for q in ((.15, .2), (.25, .2))]
    cd, cl = c.forcas(u, p); print(f"n={n} ordem {ord_} cd={cd:.5f} cl={cl:.6f} dp={p[a]-p[b]:.6f} (ref. 5,57954 0,010619 0,117520) {time.time()-t:.1f} s")


def ciclos(A, constroi, w=2/3, nu=1, minimo=200):
    H = hierarquia(sp.csr_matrix(A), constroi, minimo); return lambda r: ciclo(H, r, 0*r, nu, 1, w)


def dois(f, m):
    """Aplica f às duas componentes da velocidade."""
    return lambda r: np.r_[f(r[:m]), f(r[m:])]


def stokes(n, tol=1e-8):
    c = Canal(n); F, K, b = c.sistema(*c.bloco()); m = len(c.l1); A1 = c.nu*c.L[c.l1][:, c.l1]
    d = c.Mp.diagonal()/c.nu; s = f"n={n} ordem {len(b)}: sem {minres_prec(lambda z: K @ z, lambda r: r, b, tol, 6000)[1]}"
    da = F.diagonal(); f = splu(sp.csc_matrix(A1)).solve
    casos = [("diagonal", lambda r: r/da)] + [(nome, dois(ciclos(A1, g), m)) for nome, g in (("RS", interp_rs), ("SA", interp_sa))] + [("exato", dois(f, m))]
    for nome, A in casos:
        t = time.time(); x, k = minres_prec(lambda z: K @ z, lambda r: np.r_[A(r[:c.nl]), r[c.nl:]/d], b, tol, 6000); s += f"; {nome} {k} ({time.time()-t:.1f} s, res {nm(b-K @ x)/nm(b):.0e})"
    t = time.time(); direto(K, b); print(s, f"; direto {time.time()-t:.1f} s", flush=True)


def precs(c, u, F, schur="LSC", vel="exato", pres="exato"):
    """M^{-1} para a matriz linearizada em u; F é a matriz de Picard."""
    m = len(c.l1); F1 = sp.csc_matrix(F[:m][:, :m]); md = c.M.diagonal()[c.l1]; md = np.r_[md, md]
    f = dois(splu(F1).solve if vel == "exato" else ciclos(F1, interp_rs, nu=2), m)
    if schur == "massa": S = splu(sp.csc_matrix(c.Mp/c.nu)).solve
    else: S = schur_lsc(F, c.Bl, md)
    return prec_sela(f, S, c.Bl)


def itera(c, K, b, M, tol, m=500):
    y, r = gmres(lambda v: K @ M(v), b, 0*b, m, tol); return M(y), len(r)-1


def oseen(n, nus=(1e-2, 1e-3, 5e-4), tol=1e-8):
    for nu in nus:
        c = Canal(n, nu); z, _ = navier(c); u = c.completa(z)[0]; F, K, b = c.sistema(*c.bloco(u))
        t = c.X[c.S]; h = np.linalg.norm(c.P[c.T] - c.P[np.roll(c.T, 1, 1)], axis=2).max(1)/2; v = np.hypot(u[:c.n], u[c.n:])[c.S].max(1); pe = (v*h/2/nu).max()
        s = f"n={n} Re={.02/nu:.0f} Pe={pe:.1f} ordem {len(b)}:"
        for a, f in (("massa", "exato"), ("LSC", "exato"), ("LSC", "RS")):
            t = time.time(); M = precs(c, u, F, a, f); x, k = itera(c, K, b, M, tol); s += f" {a}/{f} {k} ({time.time()-t:.1f} s, {nm(b-K @ x)/nm(b):.0e})"
        print(s, flush=True)


def newton(n, tols=(0, 1e-8, 1e-2), picard=0):
    c = Canal(n)
    for tol in tols:
        passos = []
        def resolve(J, r):
            F, K, u = J; Fp = c.sistema(*c.bloco(u))[0]; x, k = itera(c, K, r, precs(c, u, Fp, "LSC", "RS" if n > 8 else "exato"), tol); passos.append(k); return x
        t = time.time(); z, h = navier(c, 1e-8, picard, resolve if tol else None); t = time.time()-t
        print(f"n={n} tol linear {tol}: {t:.1f} s; GMRES {passos} soma {sum(passos)}; resíduos", " ".join(f"{v/h[0]:.1e}" for v in h), np.round(c.forcas(*c.completa(z)), 5), flush=True)


def schur(n):
    """Autovalores de S em relação à massa da pressão e à sua diagonal."""
    from scipy.linalg import eigvalsh
    c = Canal(n); F = c.sistema(*c.bloco())[0]; S = c.Bl @ splu(sp.csc_matrix(F)).solve(c.Bl.T.toarray()); Mp = c.Mp.toarray()/c.nu; D = np.diag(np.diag(Mp))
    for nome, Q in (("massa", Mp), ("diagonal", D)): w = eigvalsh(S, Q); print(f"n={n} {nome}: {np.round(w[:4], 4)} ... {w[-1]:.3f}")
    w = eigvalsh(Mp, D); print("  diagonal -> massa", w[0], w[-1]); A = c.nu*c.L[c.l1][:, c.l1]; d = A.diagonal(); x = np.random.rand(len(d))
    for _ in range(300): x = A @ x/d; x /= nm(x)
    print("  Lambda(D^-1 A)", x @ (A @ x)/(x @ (d*x)))


def corrente(c, u):
    """Função de corrente: grad psi = (-v, u), por mínimos quadrados."""
    um = np.ones(c.n); Cx, Cy = [conveccao_p2(c.P, c.T, c.S, np.column_stack(a))[0] for a in ((um, 0*um), (0*um, um))]
    r = Cy.T @ u[:c.n] - Cx.T @ u[c.n:]; i = np.flatnonzero(c.X[:, 1] > 1e-9); q = np.zeros(c.n); q[i] = splu(sp.csc_matrix(c.L[i][:, i])).solve(r[i]); return q


def resultado(n):
    """Partes do arrasto, comparação com Stokes e comprimento da recirculação."""
    c = Canal(n); us, ps = c.completa(direto(*c.sistema(*c.bloco())[1:])); r = c.nu*sp.block_diag([c.L, c.L]) @ us + c.B.T @ ps
    z, _ = navier(c); u, p = c.completa(z); cd, cl = c.forcas(u, p)
    v = np.flatnonzero(np.hypot(*(c.P-.2).T) < .0501); v = v[np.argsort(np.arctan2(*(c.P[v]-.2).T[::-1]))]; w = np.roll(v, -1); q = (p[v]+p[w])/2; d = c.P[w]-c.P[v]
    dp = -(q*d[:, 1]).sum()*500
    from matplotlib.tri import Triangulation, LinearTriInterpolator; S = c.S
    t2 = Triangulation(*c.X.T, np.concatenate([S[:, [0, 3, 5]], S[:, [3, 1, 4]], S[:, [5, 4, 2]], S[:, [3, 4, 5]]])); x = np.linspace(.26, .5, 2000); e = LinearTriInterpolator(t2, u[:c.n])(x, 0*x+.2); xr = x[np.flatnonzero(e > 0)[0]]
    print(f"n={n} cd={cd:.4f} pressão {dp:.4f} atrito {cd-dp:.4f}; Stokes {-r[c.cil].sum()*500:.4f}; recirculação {xr-.25:.4f}; |u| máx {np.hypot(u[:c.n], u[c.n:]).max():.3f}; p máx {p[v].max():.4f} min {p[v].min():.4f}")


def figuras(n):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.tri import Triangulation
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9})
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")); c = Canal(n); z, _ = navier(c); u, p = c.completa(z); q = corrente(c, u); S = c.S
    t2 = Triangulation(*c.X.T, np.concatenate([S[:, [0, 3, 5]], S[:, [3, 1, 4]], S[:, [5, 4, 2]], S[:, [3, 4, 5]]])); v = np.hypot(u[:c.n], u[c.n:]); q0 = q[c.cil].mean()
    fig = plt.figure(figsize=(6.3, 3.9), layout="constrained"); g = fig.add_gridspec(2, 2, height_ratios=[1, 1.75])
    a = fig.add_subplot(g[0, :]); m = a.tripcolor(t2, v, shading="gouraud", cmap="viridis", rasterized=True); a.tricontour(t2, q, 14, colors="w", linewidths=.4)
    a.set(aspect="equal", title="velocidade (m/s)", xlabel="$x$ (m)", ylabel="$y$ (m)"); fig.colorbar(m, ax=a, format=fmt, pad=.01, ticks=[0, .1, .2, .3, .4])
    a = fig.add_subplot(g[1, 0]); d = Canal(8); a.triplot(*d.P.T, d.T, color="0.35", lw=.4); a.set(aspect="equal", xlim=(.08, .42), ylim=(.06, .34), title="malha, $n=8$", xlabel="$x$ (m)", ylabel="$y$ (m)")
    b = fig.add_subplot(g[1, 1]); m = b.tripcolor(Triangulation(*c.P.T, c.T), p, shading="gouraud", cmap="cividis", rasterized=True, vmin=-.02, vmax=.14)
    b.tricontour(t2, q, sorted(q0 + s*k for s in (-1, 1) for k in (2e-5, 1e-4, 1e-3, 4e-3, 9e-3, 1.6e-2)), colors="w", linewidths=.6, linestyles="solid"); b.tricontour(t2, q, [q0], colors="#ff7f2a", linewidths=1)
    b.set(aspect="equal", xlim=(.08, .42), ylim=(.06, .34), title="pressão e linhas de corrente", xlabel="$x$ (m)", yticks=[]); fig.colorbar(m, ax=b, format=fmt, pad=.02)
    for a in fig.axes[:3]: a.xaxis.set_major_formatter(fmt); a.yaxis.set_major_formatter(fmt)
    for a in (fig.axes): a.tick_params(labelsize=8)
    fig.savefig("../../Figuras/cilindro.pdf", dpi=250)


if __name__ == "__main__":
    for n in map(int, sys.argv[2:]): globals()[sys.argv[1]](n)
