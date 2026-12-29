"""Testes dos códigos dos capítulos 7 e 8 que usam MPI.
Uso: mpiexec -n 4 python3 teste_paralelo.py"""
from resolve_petsc import resolve_petsc, PETSc
from autoval_slepc import autoval_slepc
from fatia_slepc import fatia_slepc
from gc_paralelo import gc_paralelo
from malha_cubo import malha_cubo
from mpi4py import MPI
import numpy as np

com = MPI.COMM_WORLD; m = 12
A = malha_cubo((m,)*3); b = np.random.default_rng(1).random(m**3)
PETSc.Options().setValue("ksp_rtol", 1e-12)
x, ksp = resolve_petsc(A, b)
y = np.concatenate(com.allgather(x.getArray()))
assert np.linalg.norm(A @ y - b) < 1e-8*np.linalg.norm(b)

c = np.zeros((m//com.size + 2, m, m)); i = com.rank*(m//com.size)
c[1:-1] = b.reshape(m, m, m)[i:i + m//com.size]
z, k = gc_paralelo(c, 1e-12)
z = np.concatenate(com.allgather(z[1:-1].copy())).ravel()
assert np.linalg.norm(z - y) < 1e-8*np.linalg.norm(y)

z, k = gc_paralelo(0*c); assert k == 0 and abs(z).max() == 0   # b = 0

from resolve_blocos import resolve_blocos
from rigidos import rigidos
from problema_koyna import problema

A, b, P, c, peso = problema(4, 35.)
R = rigidos(P); assert abs(R.T @ R - np.eye(6)).max() < 1e-12
op = PETSc.Options(); op["pc_type"] = "gamg"; passos = []
for V in (R[:, :0], R):
    x, ksp = resolve_blocos(A, b, V); passos.append(ksp.its)
    y = np.concatenate(com.allgather(x.getArray()))
    assert np.linalg.norm(A @ y - b) < 1e-10*np.linalg.norm(b)
assert passos[1] < passos[0]
op.delValue("pc_type")

A = malha_cubo((m,)*3)
if com.size == 1:        # os dois da SLEPc usam a fatoração em um processo
    l = np.linalg.eigvalsh(A.toarray())
    for s in autoval_slepc(A, 4):          # pode faltar algum repetido
        assert abs(l - s).min() < 1e-7
    w = np.sort(fatia_slepc(A, 0., 1.))
    assert len(w) == (l < 1).sum() and abs(w - l[:len(w)]).max() < 1e-7
if com.rank == 0:
    print("teste_paralelo: ok,", com.size, "processos")
