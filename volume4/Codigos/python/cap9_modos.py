"""Frequências da barragem de Koyna em 3D pela SLEPc.
Uso: python3 cap9_modos.py n [L Yr]"""
import sys
from autoval_slepc import PETSc, SLEPc
from problema_koyna import problema
import numpy as np

a = [float(s) for s in sys.argv[1:4]] + [100., .5][len(sys.argv) - 2:]
A, b, P, c, peso, M = problema(int(a[0]), a[1], a[2], True)


def matriz(A):
    p, c = (v.astype(PETSc.IntType) for v in (A.indptr, A.indices))
    B = PETSc.Mat().createAIJ(A.shape, csr=(p, c, A.data))
    B.setOption(PETSc.Mat.Option.SYMMETRIC, True)
    return B


K, Q = matriz(A), matriz(M)
E = SLEPc.EPS().create()
E.setOperators(K, Q)
E.setProblemType(SLEPc.EPS.ProblemType.GHEP)
E.setDimensions(8)
E.setTarget(0.)
E.setWhichEigenpairs(E.Which.TARGET_MAGNITUDE)
E.getST().setType("sinvert")
pc = E.getST().getKSP().getPC()
E.getST().getKSP().setType("preonly")
pc.setType("cholesky")
pc.setFactorSolverType("mumps")
E.solve()
x, _ = K.createVecs()
D = np.tile(np.eye(3), (len(P), 1))
for i in range(min(8, E.getConverged())):
    l = E.getEigenpair(i, x).real
    v = x.getArray()
    m = (v @ (M @ D))**2/(v @ (M @ v))/(peso/9.81)
    print(f"omega = {l**.5:7.3f} rad/s, massa (%): atravessada"
          f" {100*m[0]:.1f}, eixo {100*m[1]:.1f}, vertical {100*m[2]:.1f}")
