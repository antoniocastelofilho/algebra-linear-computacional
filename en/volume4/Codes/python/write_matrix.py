"""Writes the Koyna dam to a binary file, for the C++
program. Usage: python3 write_matrix.py n file"""
import sys
import numpy as np
from koyna_problem import problem
from rigid_motions import rigid_motions

A, b, P, *_ = problem(int(sys.argv[1]))
with open(sys.argv[2], "wb") as f:
    np.array([A.shape[0], A.nnz], "i8").tofile(f)
    A.indptr.astype("i8").tofile(f)
    A.indices.astype("i4").tofile(f)
    A.data.astype("f8").tofile(f)
    b.tofile(f)
    rigid_motions(P).T.copy().tofile(f)
