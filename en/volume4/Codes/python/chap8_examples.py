"""Redoes the measurements of Chapter 8. Usage, with OMP_NUM_THREADS=1:
mpiexec -n p python3 chap8_examples.py fixed 128
mpiexec -n p python3 chap8_examples.py grows 100
mpiexec -n 2 python3 chap8_examples.py message
mpiexec -n p python3 chap8_examples.py memory"""
import sys
from parallel_cg import parallel_cg
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD; task = sys.argv[1]; clock = MPI.Wtime
if task in ("fixed", "grows"):
    m = int(sys.argv[2]); nz = m//comm.size if task == "fixed" else m
    b = np.zeros((nz + 2, m, m)); b[1:-1] = 1
    comm.Barrier(); t = clock(); x, k = parallel_cg(b); t = clock() - t
    if comm.rank == 0: print(f"{task} m={m} p={comm.size}: {k} steps, {t:.2f} s, {1e3*t/k:.2f} ms per step")
elif task == "message":
    for n in (1, 10**3, 10**5, 10**6):
        x = np.zeros(n); N = 2000 if n <= 1000 else 100; comm.Barrier(); t = clock()
        for _ in range(N):
            if comm.rank == 0: comm.Send(x, 1); comm.Recv(x, 1)
            else: comm.Recv(x, 0); comm.Send(x, 0)
        if comm.rank == 0: print(f"{n} numbers: {(clock() - t)/N/2*1e6:.2f} microseconds")
elif task == "memory":
    n = 40_000_000//comm.size; a, b, w = np.ones(n), np.ones(n), np.empty(n); t = 9.
    for _ in range(6):
        comm.Barrier(); s = clock(); np.multiply(a, 3., out=w); np.add(w, b, out=w); comm.Barrier(); t = min(t, clock() - s)
    if comm.rank == 0: print(f"p={comm.size}: {40*comm.size*n/1e9/t:.0f} GB/s")
