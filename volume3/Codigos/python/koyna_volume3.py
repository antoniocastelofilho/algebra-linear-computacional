"""Números e figuras do estudo de caso da barragem de Koyna em 3D (Capítulo 9).
Uso: python koyna_volume3.py passos|direto|fisica|mole|perfil|figuras [n ...]"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from malha_koyna3d import malha_koyna3d
from monta_tijolos import monta_tijolos
from tijolo_elastico import tijolo_elastico
from forcas_koyna3d import forcas_koyna3d
from rigidos import rigidos
from hierarquia_rigida import hierarquia_rigida
from ciclo import ciclo
from gradprec import gradprec
YC, NU, PESO, NIVEL = 31027e3, 0.15, 2643*9.81/1000, 91.75     # kN, m


def problema(n, rocha=0.5, faixa=0.05):
    """Sistema da barragem. rocha e faixa: módulos de Young, relativos ao concreto (faixa = 0: sem faixa)."""
    P, T = malha_koyna3d(n); c = P[T].mean(axis=1); Y = np.full(len(T), YC)
    r = c[:, 1] < 0; Y[r] *= rocha
    if faixa: Y[r & (c[:, 2] > 40) & (c[:, 2] < 60)] = faixa*YC
    K = monta_tijolos(P, T, Y, NU); f = forcas_koyna3d(P, T, PESO, NIVEL)
    fixo = (P[:, 1] < -70+1e-6) | (P[:, 0] < -70+1e-6) | (P[:, 0] > 140-1e-6)
    l = np.flatnonzero(np.repeat(~fixo, 3))
    A = sp.csr_matrix(K[l][:, l]); A.sort_indices()
    return P, T, Y, A, f, l


def resolve(A, b, V, tol=1e-8, w=1/3):
    t = time.time(); H = hierarquia_rigida(A, V, 3, 400); t1 = time.time()
    x, k = gradprec(lambda v: A @ v, lambda r: ciclo(H, r, 0*r, 1, 1, w), b, 0*b, tol, 2000)
    return x, k, t1-t, time.time()-t1, H


def passos(n, faixa=0.05):
    t = time.time(); P, T, Y, A, f, l = problema(n, faixa=faixa); b = f[l]; V = rigidos(P)[l]
    print(f"n={n} faixa={faixa} N={A.shape[0]} nu/N={A.nnz/A.shape[0]:.1f} montagem {time.time()-t:.1f} s", flush=True)
    d = 1/A.diagonal(); t = time.time()
    k = gradprec(lambda v: A @ v, lambda r: d*r, b, 0*b, 1e-8, 5000)[1]; print(f"  diagonal {k} passos {time.time()-t:.1f} s", flush=True)
    for q in (3, 6):
        x, k, tp, ts, H = resolve(A, b, V[:, :q])
        c = sum(B.nnz if Q is not None else B.size for B, Q in H)/A.nnz
        print(f"  {q} vetores: {k} passos, preparar {tp:.1f} s, resolver {ts:.1f} s, niveis {[B.shape[0] for B, _ in H]}, complexidade {c:.2f}", flush=True)


def direto(n):
    A, f, l = problema(n)[3:]; t = time.time()
    F = splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); a = time.time()
    x = F.solve(f[l]); print(f"n={n} fatorar {a-t:.1f} s resolver {time.time()-a:.2f} s nu(L)/nu(A) {F.L.nnz/A.nnz:.0f} residuo {np.linalg.norm(f[l]-A @ x)/np.linalg.norm(f[l]):.0e}")


def solucao(n, **k):
    P, T, Y, A, f, l = problema(n, **k); U = np.zeros(len(f)); U[l] = resolve(A, f[l], rigidos(P)[l])[0]
    U = U.reshape(-1, 3); S = np.zeros((len(T), 6))
    for i in range(0, len(T), 20000):
        t = T[i:i+20000]; B = tijolo_elastico(P[t], Y[i:i+20000], NU)[1]
        S[i:i+20000] = np.einsum("eij,ej->ei", B, U[t].reshape(len(t), 24))/1000
    return P, T, U, S


CASOS = (("rocha rígida", dict(rocha=1e4, faixa=0)), ("rocha", dict(faixa=0)), ("rocha com faixa", {}))


def base(n, P, T, S):
    """Médias, por posição z, da tensão vertical na primeira camada do muro, e sigma_z em x = 35, y = 5."""
    c = P[T].mean(axis=1); zs = np.unique(np.round(c[:, 2], 6)); ys = np.unique(np.round(c[c[:, 1] > 0, 1], 6))
    sy = []; sz = []
    for z in zs:
        i = abs(c[:, 2]-z) < 1e-3; j = i & (abs(c[:, 1]-ys[0]) < 1e-3); sy.append(S[j, 1].mean())
        v = []
        for y in ys[:4]:
            j = np.flatnonzero(i & (abs(c[:, 1]-y) < 1e-3)); v.append(np.interp(35, c[j, 0], S[j, 2]))
        sz.append(np.interp(5, ys[:4], v))
    return zs, np.array(sy), np.array(sz)


def fisica(n, casos=CASOS):
    for nome, k in casos:
        P, T, U, S = solucao(n, **k); c = P[T].mean(axis=1); m = c[:, 1] > 0
        q = np.flatnonzero((P[:, 1] > 103-1e-6) & (abs(P[:, 0]) < 1e-9)); u = 1000*U[q, 0]; zs, sy, sz = base(n, P, T, S)
        f = (zs > 40) & (zs < 60); i = np.flatnonzero(m)[np.argmax(S[m, 2])]
        print(f"n={n} {nome}: crista {u[0]:.2f} mm na ponta e {u[len(u)//2]:.2f} no meio; sigma_y na base: {sy[f].mean():.2f} em 40<z<60, "
              f"{sy[~f].mean():.2f} fora, mínimo {sy.min():.2f}; sigma_z(35, 5, 50) = {np.interp(50, zs, sz):.2f}; maior sigma_z {S[i, 2]:.2f} em {np.round(c[i], 1).tolist()}", flush=True)


def perfil(n, y0=5):
    """Média, na largura, da tensão sigma_z no meio do trecho, na altura y0."""
    P, T, U, S = solucao(n); c = P[T].mean(axis=1); zs = np.unique(np.round(c[:, 2], 6)); m = abs(c[:, 2]-50) < zs[1]-zs[0]
    ys = np.unique(np.round(c[m & (c[:, 1] > 0), 1], 6)); s = [S[m & (abs(c[:, 1]-y) < 1e-3), 2].mean() for y in ys]
    print(f"n={n} sigma_z média na largura, z = 50, y = {y0}: {np.interp(y0, ys, s):.3f}; por altura", [(round(float(y), 1), round(float(v), 2)) for y, v in zip(ys, s)][:8])


def figuras(n):
    """koyna3d_malha.pdf, com n = 7, e koyna3d_base.pdf, com o n dado."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    P, T, U, S = solucao(7); c = P[T].mean(axis=1); Q = P + 1200*U
    F = T[:, [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]].reshape(-1, 4)
    _, i, k = np.unique(np.sort(F, axis=1), axis=0, return_index=True, return_counts=True); i = i[k == 1]; e = i // 6
    cor = np.where(c[e, 1] > 0, "#c9ced6", np.where((c[e, 2] > 40) & (c[e, 2] < 60), "#e08a3c", "#e9dfc8"))
    fig = plt.figure(figsize=(4.6, 3.5)); ax = fig.add_axes([-0.12, -0.12, 1.24, 1.26], projection="3d", proj_type="ortho")
    ax.add_collection3d(Poly3DCollection(Q[F[i]][:, :, [0, 2, 1]], facecolors=cor, edgecolors="#444444", linewidths=0.35))
    ax.set_xlim(-70, 140); ax.set_ylim(0, 100); ax.set_zlim(-70, 103); ax.set_box_aspect((210, 100, 173)); ax.view_init(22, -58); ax.set_axis_off()
    fig.savefig("../../Figuras/koyna3d_malha.pdf"); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.1), layout="constrained")
    for k, est, nome in ((dict(faixa=0), "--", "sem a faixa"), ({}, "-", "com a faixa")):
        P, T, U, S = solucao(n, **k); c = P[T].mean(axis=1); zs, sy, _ = base(n, P, T, S); s = c[:, 1] > 0; s &= c[:, 1] < c[s, 1].min()+1e-3
        ax[0].plot(zs, sy, "k"+est, lw=1.2, label=nome); ax[1].plot(zs, [S[s & (abs(c[:, 2]-z) < 1e-3), 2].mean() for z in zs], "k"+est, lw=1.2, label=nome)
    for a, t in zip(ax, (r"$\sigma_y$ (MPa)", r"$\sigma_z$ (MPa)")):
        a.axvspan(40, 60, color="#e08a3c", alpha=.35, lw=0); a.set_xlabel("$z$ (m)"); a.set_ylabel(t); a.set_xlim(0, 100); a.spines[["top", "right"]].set_visible(False)
        a.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax[1].axhline(0, color="0.6", lw=.6, zorder=0); ax[0].legend(frameon=False, fontsize=8, ncols=2, loc="lower left", bbox_to_anchor=(0, .98))
    fig.savefig("../../Figuras/koyna3d_base.pdf"); plt.close(fig)


def mole(n):
    """O que dariam os modelos planos: toda a rocha com o módulo da faixa."""
    fisica(n, (("toda a rocha fraca", dict(rocha=0.05, faixa=0)),))


if __name__ == "__main__":
    for n in map(int, sys.argv[2:]): dict(passos=passos, direto=direto, fisica=fisica, mole=mole, perfil=perfil, figuras=figuras)[sys.argv[1]](n)
