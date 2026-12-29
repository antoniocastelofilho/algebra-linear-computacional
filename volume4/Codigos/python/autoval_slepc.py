import sys
import slepc4py
slepc4py.init(sys.argv)
from petsc4py import PETSc
from slepc4py import SLEPc


def autoval_slepc(A, k, s=0.0):
    """Os k autovalores de A, simétrica, mais perto de s,
    pela SLEPc, com translação e inversão. A linha de
    comando permite outras escolhas.
    """
    p = A.indptr.astype(PETSc.IntType)
    c = A.indices.astype(PETSc.IntType)
    M = PETSc.Mat().createAIJ(A.shape, csr=(p, c, A.data))
    E = SLEPc.EPS().create()
    E.setOperators(M)
    E.setProblemType(SLEPc.EPS.ProblemType.HEP)
    E.setDimensions(k)
    E.setTarget(s)
    E.setWhichEigenpairs(E.Which.TARGET_MAGNITUDE)
    E.getST().setType("sinvert")
    E.setFromOptions()
    E.solve()
    n = E.getConverged()
    return [E.getEigenvalue(i).real for i in range(n)]
