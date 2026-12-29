# Volume 4: Numerical Software in Practice

The programs of Chapters 1 to 4 require NumPy, SciPy, Numba, and threadpoolctl. From Chapter 5 on, also
scikit-sparse (0.5 or newer), python-mumps, PyAMG, petsc4py, slepc4py, and mpi4py, all of them on conda-forge. The file
`environment.yml`, in the main folder, installs everything.

## Python

In `Codes/python`, one function per file, and also these programs:

- `test_vol4.py` tests the functions, and `test_parallel.py`, those that use MPI: `mpiexec -n 4 python3 test_parallel.py`.
- `chap1_2_examples.py`, `chap3_4_examples.py`, `chap5_examples.py`, and `chap6_examples.py` redo the measurements. Give
  the name of the part, as in `python3 chap1_2_examples.py 2b`.
- `chap7_examples.py`, `chap7_slepc.py`, `chap7_svd.py`, `chap8_examples.py`, `chap9_koyna.py`, `chap9_modes.py`, and
  `chap9_examples.py` do the same for the last chapters. The usage is at the beginning of each file.
- `figures_vol4.py` redoes the figures of Chapters 2, 5, and 6, and `figure_koyna.py`, that of Chapter 9. They require
  Matplotlib.
- `solve_xp.py` works with NumPy or with CuPy. It was not tested with CuPy, for lack of a graphics card.

The times of the book were measured on a virtual Xeon processor with 4 cores and 15 GB of memory, in December 2026.

## Other languages

From the folder `Codes`:

| File | How to compile or run |
|---|---|
| `c/solve.c` | `cc c/solve.c -llapacke -llapack -lblas -lm` |
| `c/solve_eigen.cpp` | `c++ -I<folder of Eigen> c/solve_eigen.cpp` |
| `c/solve_hypre.c` | `mpicc c/solve_hypre.c -lHYPRE -lm` |
| `fortran/solve.f90` | `gfortran fortran/solve.f90 -llapack -lblas` |
| `fortran/solve_scalapack.f90` | `mpifort -fallow-argument-mismatch fortran/solve_scalapack.f90 -lscalapack -llapack -lblas`, and then `mpiexec -n 4 ./a.out 5000 64` |
| `trilinos/solve_muelu.cpp` | `mpicxx -std=c++17 -fopenmp trilinos/solve_muelu.cpp` and the libraries of Trilinos (muelu, belostpetra, belos, tpetra, xpetra, teuchos\*, kokkos\*); with Trilinos 17, `-std=c++20` |
| `trilinos/koyna_muelu.cpp` | compiled like the previous one; see below |
| `julia/compare.jl` | `julia julia/compare.jl` |
| `matlab/compare.m` | `octave matlab/compare.m` |

The program `koyna_muelu.cpp` reads the matrix from a file, which is written with `python3 write_matrix.py 14 k14.bin`, in
the folder `python`. Then, `mpiexec -n 4 ./a.out k14.bin 6 0.02`.
