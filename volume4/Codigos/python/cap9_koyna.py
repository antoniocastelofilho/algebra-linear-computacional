"""Medidas da barragem de Koyna, capítulo 9.
Uso: mpiexec -n 4 python3 cap9_koyna.py -n 14 [-rot 0|3|6]
[-bloco 1] [opções da PETSc]"""
from resolve_blocos import resolve_blocos, PETSc
from problema_koyna import problema
from rigidos import rigidos
import numpy as np

op, rel = PETSc.Options(), PETSc.Log.getTime
A, b, P, c, peso = problema(op.getInt("n", 7))
R = rigidos(P)[:, :op.getInt("rot", 6)]
if not op.hasName("ksp_rtol"):
    op["ksp_rtol"] = 1e-8
t = rel()
x, ksp = resolve_blocos(A, b, R, op.getInt("bloco", 3))
t = rel() - t
M, _ = ksp.getOperators()
r = M.createVecLeft()
r.setArray(b[slice(*M.getOwnershipRange())])
nb = r.norm()
r.axpy(-1, M @ x)
i, f = x.getOwnershipRange()
u = x.comm.tompi4py().allreduce(x[c] if i <= c < f else 0.)
PETSc.Sys.Print(f"{len(b)} incógnitas, {ksp.its} passos, "
                f"{t:.2f} s, resíduo {r.norm()/nb:.0e}, "
                f"crista {1e3*u:.4f} mm")
