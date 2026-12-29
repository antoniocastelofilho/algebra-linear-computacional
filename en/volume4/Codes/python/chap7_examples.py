"""Reproduces the numbers of PETSc and SLEPc in Chapter 7.
Usage: mpiexec -n 4 python3 chap7_examples.py m [jumps] [ones] [PETSc options]"""
import sys
from petsc_solve import petsc_solve, PETSc
import numpy as np
from cube_mesh import cube_mesh

m = int(sys.argv[1]); g = np.random.default_rng(0); clock = PETSc.Log.getTime
c = None
if "jumps" in sys.argv:
    c = 10.**(4*g.integers(0, 2, (4,)*3))
    for e in range(3): c = np.repeat(c, -(-m//4), e)
    c = c[(slice(m),)*3]
A = cube_mesh((m,)*3, c); b = np.ones(m**3) if "ones" in sys.argv else g.random(m**3); PETSc.COMM_WORLD.barrier(); t = clock()
x, ksp = petsc_solve(A, b); t = clock() - t
M = ksp.getOperators()[0]; r = x.duplicate(); q = x.duplicate(); r.setArray(b[slice(*M.getOwnershipRange())]); M.mult(x, q); q.aypx(-1, r)
x.zeroEntries(); r2 = r.copy(); PETSc.COMM_WORLD.barrier(); t1 = clock(); ksp.solve(r2, x); t1 = clock() - t1       # second system: only the solution
PETSc.Sys.Print(f"m={m} processes={PETSc.COMM_WORLD.size} {ksp.type}+{ksp.pc.type} steps {ksp.its} reason {ksp.reason} total {t:.2f} s, solution {t1:.2f} s, residual {q.norm()/r.norm():.0e}")
