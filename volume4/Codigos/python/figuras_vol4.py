"""Figuras dos capítulos 2, 5 e 6 do volume 4. Uso: python3 figuras_vol4.py
As curvas usam os números das tabelas dos Exemplos bx_ex_niveis e it4_ex_cruza."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sksparse import cholmod
from malha_cubo import malha_cubo
plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False})
pasta = "../../Figuras/"
estilo = (("o-", "0"), ("s--", ".35"), ("^:", ".55"))

n = [100, 500, 1000, 2000, 4000]                       # velocidade de cada nível da BLAS
F = {"1 thread": ((12, 3.8, 3.5, 2.6, 2.2), (12, 19, 6.7, 6.6, 4.0), (78, 75, 79, 84, 87)),
     "4 threads": ((10, 39, 14, 14, 7.3), (13, 15, 19, 18, 18), (82, 262, 304, 324, 344))}
fig, eixos = plt.subplots(1, 2, figsize=(5.6, 2.55), sharey=True)
for ax, (nome, dados) in zip(eixos, F.items()):
    for y, r, (e, c) in zip(dados[::-1], ("gemm (nível 3)", "gemv (nível 2)", "axpy (nível 1)"), estilo): ax.loglog(n, y, e, color=c, ms=4, lw=1.2, label=r)
    ax.set_title(nome, fontsize=9); ax.set_xlabel("$n$"); ax.set_xticks([100, 1000, 4000], ["100", "1000", "4000"]); ax.minorticks_off()
eixos[0].set_ylabel("Gflop/s"); eixos[0].set_yticks([1, 10, 100], ["1", "10", "100"])
fig.legend(*eixos[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="lower center")
fig.tight_layout(rect=(0, .1, 1, 1)); fig.savefig(pasta + "blas_niveis.pdf"); plt.close(fig)

A = malha_cubo((20, 20)).tocsc()                       # entradas não nulas de L em três ordens
fig, eixos = plt.subplots(1, 3, figsize=(5.6, 2.15))
for ax, o, nome in zip(eixos, ("natural", "amd", "metis"), ("natural", "AMD", "METIS")):
    p = np.arange(400) if o == "natural" else cholmod.cho_factor(A, order=o).get_perm()
    L = np.tril(abs(np.linalg.cholesky(A[p][:, p].toarray())) > 1e-14); print(o, L.sum())
    i, j = np.nonzero(L); ax.plot(j, i, "k.", ms=.7, mew=0, rasterized=False); ax.set(xlim=(-2, 401), ylim=(401, -2), aspect="equal", xticks=[], yticks=[])
    ax.spines[["top", "right"]].set_visible(True); ax.set_title(nome, fontsize=9); ax.set_xlabel(f"{L.sum()} entradas".replace(".", ","), fontsize=8)
fig.tight_layout(); fig.savefig(pasta + "preenchimento.pdf"); plt.close(fig)

T = {"duas dimensões": ((62500, 250000, 1e6), (.07, .32, 1.6), (62500, 250000, 1e6), (.18, .69, 3.2)),
     "três dimensões": ((8000, 64000, 250047, 512000), (.02, .66, 4.1, 11.7), (8000, 64000, 250047, 512000, 1e6), (.04, .24, 1.1, 2.5, 5.6))}
fig, eixos = plt.subplots(1, 2, figsize=(5.6, 2.3), sharey=True)
for ax, (nome, (a, b, c, d)) in zip(eixos, T.items()):
    ax.loglog(a, b, "o-", color="0", ms=4, lw=1.2, label="CHOLMOD"); ax.loglog(c, d, "s--", color=".45", ms=4, lw=1.2, label="cg_amg")
    ax.set_title(nome, fontsize=9); ax.set_xlabel("incógnitas"); ax.set_xticks([1e4, 1e5, 1e6]); ax.set_xlim(6e3, 1.4e6); ax.minorticks_off()
eixos[0].set_ylabel("tempo (s)"); eixos[0].set_yticks([.1, 1, 10], ["0,1", "1", "10"]); eixos[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(pasta + "direto_iterativo.pdf")
