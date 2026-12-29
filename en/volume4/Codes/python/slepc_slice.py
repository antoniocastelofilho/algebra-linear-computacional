import sys
import slepc4py
slepc4py.init(sys.argv)
from petsc4py import PETSc
from slepc4py import SLEPc


def slepc_slice(A, a, b):
    """All the eigenvalues of A, symmetric, in the
    interval [a, b]. SLEPc counts how many there are, by
    the inertia of A - a I and A - b I, and searches until
    it finds them all.
    """
    p = A.indptr.astype(PETSc.IntType)
    c = A.indices.astype(PETSc.IntType)
    M = PETSc.Mat().createAIJ(A.shape, csr=(p, c, A.data))
    M.setOption(PETSc.Mat.Option.SYMMETRIC, True)
    E = SLEPc.EPS().create()
    E.setOperators(M)
    E.setProblemType(SLEPc.EPS.ProblemType.HEP)
    E.setWhichEigenpairs(E.Which.ALL)
    E.setInterval(a, b)
    st = E.getST()
    st.setType("sinvert")
    st.getKSP().setType("preonly")
    st.getKSP().getPC().setType("cholesky")
    E.setFromOptions()
    E.solve()
    n = E.getConverged()
    return [E.getEigenvalue(i).real for i in range(n)]
