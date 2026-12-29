"""Reproduz os números da PETSc e da SLEPc no capítulo 7.
Uso: mpiexec -n 4 python3 cap7_exemplos.py m [saltos] [uns] [opções da PETSc]"""
import sys
from resolve_petsc import resolve_petsc, PETSc
import numpy as np
from malha_cubo import malha_cubo

m = int(sys.argv[1]); g = np.random.default_rng(0); rel = PETSc.Log.getTime
c = None
if "saltos" in sys.argv:
    c = 10.**(4*g.integers(0, 2, (4,)*3))
    for e in range(3): c = np.repeat(c, -(-m//4), e)
    c = c[(slice(m),)*3]
A = malha_cubo((m,)*3, c); b = np.ones(m**3) if "uns" in sys.argv else g.random(m**3); PETSc.COMM_WORLD.barrier(); t = rel()
x, ksp = resolve_petsc(A, b); t = rel() - t
M = ksp.getOperators()[0]; r = x.duplicate(); q = x.duplicate(); r.setArray(b[slice(*M.getOwnershipRange())]); M.mult(x, q); q.aypx(-1, r)
x.zeroEntries(); r2 = r.copy(); PETSc.COMM_WORLD.barrier(); t1 = rel(); ksp.solve(r2, x); t1 = rel() - t1       # segundo sistema: só a solução
PETSc.Sys.Print(f"m={m} processos={PETSc.COMM_WORLD.size} {ksp.type}+{ksp.pc.type} passos {ksp.its} motivo {ksp.reason} total {t:.2f} s, solução {t1:.2f} s, resíduo {q.norm()/r.norm():.0e}")
