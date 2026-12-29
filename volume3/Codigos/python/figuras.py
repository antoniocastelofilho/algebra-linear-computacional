"""Calcula os dados das figuras dos capítulos 4 e 5 (pasta Figuras).

fig4_*.txt: passos ou produtos e log10 do resíduo relativo.
fig5.tex: os autovalores de M^{-1}A, divididos pelo maior, em log10."""
from pathlib import Path
import numpy as np
import scipy.linalg as sl
from metodos_iterativos import *
from cap4_5_exemplos import conveccao3d, fatora
nm = np.linalg.norm
pasta = Path(__file__).parents[2] / "Figuras"


def grava(nome, x, h):
    linhas = [f"{a} {np.log10(max(v, 1e-7)):.3f}" for a, v in zip(x, h)]
    (pasta / f"fig4_{nome}.txt").write_text("\n".join(linhas) + "\n")


def fig4():
    n = 20; b = np.random.default_rng(5).standard_normal(n**3); K = poisson3d(n)
    for gm, s in ((0., "a"), (5., "b")):
        A = conveccao3d(n, gm); P = lambda z: A @ z
        h = gmres(P, b, 0*b, 250, 1e-6)[1]; grava("gmres_" + s, range(len(h)), np.array(h)/nm(b))
        h = gmres_m(P, b, 0*b, 10, 1e-6, 3000)[1]; grava("gmres10_" + s, range(len(h)), np.array(h)/nm(b))
        k = bicgstab(P, b, 0*b, 1e-6, 1500)[1]
        h = [nm(b - P(bicgstab(P, b, 0*b, 1e-6, j)[0]))/nm(b) for j in range(k + 1)]
        grava("bicgstab_" + s, range(0, 2*k + 1, 2), h); print(gm, k, max(h))
    for s, nome in ((0., "0"), (.1, "1"), (.5, "5")):
        P = lambda z: K @ z - s*z; k = minres(P, b, 1e-6, 999)[1]; js = range(0, k + 1, 2)
        grava("minres_" + nome, js, [nm(b - P(minres(P, b, 1e-6, j)[0]))/nm(b) for j in js]); print(s, k)


def fig5():
    n = 10; A = poisson3d(n); I = np.eye(n**3); mu = 2*np.sin(np.pi/(2*(n+1)))**2; linhas = []
    casos = (lambda r: r/6, fatora(A, omega=2 - 2*np.sqrt(mu)), fatora(A), fatora(A, modificada=True))
    for i, M in enumerate(casos):
        C = np.column_stack([M(c) for c in I]); G = np.linalg.cholesky((C + C.T)/2)
        e = np.linalg.eigvalsh(G.T @ (A @ G)); print(i, e[0], e[-1], e[-1]/e[0])
        for v in np.unique(np.log10(e/e[-1]).round(3)):
            linhas.append(f"\\draw ({v:.3f},{-i})--+(0,0.5);")
    (pasta / "fig5.tex").write_text("\n".join(linhas) + "\n")


if __name__ == "__main__":
    fig4(); fig5()
