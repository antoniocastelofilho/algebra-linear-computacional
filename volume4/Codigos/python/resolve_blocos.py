import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc


def resolve_blocos(A, b, R, bloco=3):
    """Resolve A x = b com a PETSc. A matriz tem três
    incógnitas por ponto, e as colunas de R são os
    vetores que o multigrid deve preservar.
    """
    com, n = PETSc.COMM_WORLD, len(b)//3
    i = 3*(n*com.rank//com.size)     # sem partir um ponto
    f = 3*(n*(com.rank + 1)//com.size)
    S = A[i:f]
    p = S.indptr.astype(PETSc.IntType)
    c = S.indices.astype(PETSc.IntType)
    t = (f - i, 3*n)
    M = PETSc.Mat().createAIJ((t, t), bloco,
                              csr=(p, c, S.data))
    V = PETSc.Vec
    v = [V().createWithArray(r[i:f].copy(), t, bloco)
         for r in R.T]
    if v:
        N = PETSc.NullSpace().create(vectors=v)
        M.setNearNullSpace(N)
    x, r = M.createVecs()
    r.setArray(b[i:f])
    ksp = PETSc.KSP().create()
    ksp.setOperators(M)
    ksp.setType("cg")
    ksp.setNormType(ksp.NormType.UNPRECONDITIONED)
    ksp.setFromOptions()
    ksp.solve(r, x)
    return x, ksp
