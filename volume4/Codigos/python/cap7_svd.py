"""Os menores valores singulares pela SLEPc, capítulo 7. Uso:
python3 cap7_svd.py [-svd_type trlanczos] -svd_ncv 60"""
import sys
import slepc4py
slepc4py.init(sys.argv)
from petsc4py import PETSc
from slepc4py import SLEPc
import numpy as np

n = 60; d = np.logspace(0, -12, n); g = np.random.default_rng(0)
Q, W = (np.linalg.qr(g.standard_normal((n, n)))[0] for _ in range(2))
A = PETSc.Mat().createDense((n, n), array=(Q*d @ W.T).ravel()); A.assemble()
S = SLEPc.SVD().create(); S.setOperator(A); S.setDimensions(3)
S.setWhichSingularTriplets(S.Which.SMALLEST); S.setFromOptions(); S.solve()
print(S.getType(), [f"{S.getValue(i):.2e}" for i in range(S.getConverged())][:3], "exatos", d[::-1][:3])
