"""Grava a barragem de Koyna em um arquivo binário, para o
programa em C++. Uso: python3 grava_matriz.py n arquivo"""
import sys
import numpy as np
from problema_koyna import problema
from rigidos import rigidos

A, b, P, *_ = problema(int(sys.argv[1]))
with open(sys.argv[2], "wb") as f:
    np.array([A.shape[0], A.nnz], "i8").tofile(f)
    A.indptr.astype("i8").tofile(f)
    A.indices.astype("i4").tofile(f)
    A.data.astype("f8").tofile(f)
    b.tofile(f)
    rigidos(P).T.copy().tofile(f)
