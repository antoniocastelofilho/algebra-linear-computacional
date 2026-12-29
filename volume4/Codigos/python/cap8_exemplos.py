"""Refaz as medidas do capítulo 8. Uso, com OMP_NUM_THREADS=1:
mpiexec -n p python3 cap8_exemplos.py fixo 128
mpiexec -n p python3 cap8_exemplos.py cresce 100
mpiexec -n 2 python3 cap8_exemplos.py mensagem
mpiexec -n p python3 cap8_exemplos.py memoria"""
import sys
from gc_paralelo import gc_paralelo
from mpi4py import MPI
import numpy as np

com = MPI.COMM_WORLD; caso = sys.argv[1]; rel = MPI.Wtime
if caso in ("fixo", "cresce"):
    m = int(sys.argv[2]); nz = m//com.size if caso == "fixo" else m
    b = np.zeros((nz + 2, m, m)); b[1:-1] = 1
    com.Barrier(); t = rel(); x, k = gc_paralelo(b); t = rel() - t
    if com.rank == 0: print(f"{caso} m={m} p={com.size}: {k} passos, {t:.2f} s, {1e3*t/k:.2f} ms por passo")
elif caso == "mensagem":
    for n in (1, 10**3, 10**5, 10**6):
        x = np.zeros(n); N = 2000 if n <= 1000 else 100; com.Barrier(); t = rel()
        for _ in range(N):
            if com.rank == 0: com.Send(x, 1); com.Recv(x, 1)
            else: com.Recv(x, 0); com.Send(x, 0)
        if com.rank == 0: print(f"{n} números: {(rel() - t)/N/2*1e6:.2f} microssegundos")
elif caso == "memoria":
    n = 40_000_000//com.size; a, b, w = np.ones(n), np.ones(n), np.empty(n); t = 9.
    for _ in range(6):
        com.Barrier(); s = rel(); np.multiply(a, 3., out=w); np.add(w, b, out=w); com.Barrier(); t = min(t, rel() - s)
    if com.rank == 0: print(f"p={com.size}: {40*com.size*n/1e9/t:.0f} GB/s")
