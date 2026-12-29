"""Computes the data of the figures of Chapters 4 and 5 (folder Figures).

fig4_*.txt: steps or products and log10 of the relative residual.
fig5.tex: the eigenvalues of M^{-1}A, divided by the largest, in log10."""
from pathlib import Path
import numpy as np
import scipy.linalg as sl
from iterative_methods import *
from chap4_5_examples import convection3d, factorize
nm = np.linalg.norm
folder = Path(__file__).parents[2] / "Figures"


def save(name, x, h):
    lines = [f"{a} {np.log10(max(v, 1e-7)):.3f}" for a, v in zip(x, h)]
    (folder / f"fig4_{name}.txt").write_text("\n".join(lines) + "\n")


def fig4():
    n = 20; b = np.random.default_rng(5).standard_normal(n**3); K = poisson3d(n)
    for gm, s in ((0., "a"), (5., "b")):
        A = convection3d(n, gm); P = lambda z: A @ z
        h = gmres(P, b, 0*b, 250, 1e-6)[1]; save("gmres_" + s, range(len(h)), np.array(h)/nm(b))
        h = gmres_m(P, b, 0*b, 10, 1e-6, 3000)[1]; save("gmres10_" + s, range(len(h)), np.array(h)/nm(b))
        k = bicgstab(P, b, 0*b, 1e-6, 1500)[1]
        h = [nm(b - P(bicgstab(P, b, 0*b, 1e-6, j)[0]))/nm(b) for j in range(k + 1)]
        save("bicgstab_" + s, range(0, 2*k + 1, 2), h); print(gm, k, max(h))
    for s, name in ((0., "0"), (.1, "1"), (.5, "5")):
        P = lambda z: K @ z - s*z; k = minres(P, b, 1e-6, 999)[1]; js = range(0, k + 1, 2)
        save("minres_" + name, js, [nm(b - P(minres(P, b, 1e-6, j)[0]))/nm(b) for j in js]); print(s, k)


def fig5():
    n = 10; A = poisson3d(n); I = np.eye(n**3); mu = 2*np.sin(np.pi/(2*(n+1)))**2; lines = []
    cases = (lambda r: r/6, factorize(A, omega=2 - 2*np.sqrt(mu)), factorize(A), factorize(A, modified=True))
    for i, M in enumerate(cases):
        C = np.column_stack([M(c) for c in I]); G = np.linalg.cholesky((C + C.T)/2)
        e = np.linalg.eigvalsh(G.T @ (A @ G)); print(i, e[0], e[-1], e[-1]/e[0])
        for v in np.unique(np.log10(e/e[-1]).round(3)):
            lines.append(f"\\draw ({v:.3f},{-i})--+(0,0.5);")
    (folder / "fig5.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    fig4(); fig5()
