# Volume 4: Softwares e Indicações de Uso

Os programas dos Capítulos 1 a 4 precisam de NumPy, SciPy, Numba e threadpoolctl. A partir do Capítulo 5, também de
scikit-sparse (0.5 ou mais novo), python-mumps, PyAMG, petsc4py, slepc4py e mpi4py, todos no conda-forge. O arquivo
`environment.yml`, na pasta principal, instala tudo.

## Python

Em `Codigos/python`, uma função por arquivo, e mais estes programas:

- `teste_vol4.py` testa as funções, e `teste_paralelo.py`, as que usam MPI: `mpiexec -n 4 python3 teste_paralelo.py`.
- `cap1_2_exemplos.py`, `cap3_4_exemplos.py`, `cap5_exemplos.py` e `cap6_exemplos.py` refazem as medidas. Dê o nome da
  parte, como em `python3 cap1_2_exemplos.py 2b`.
- `cap7_exemplos.py`, `cap7_slepc.py`, `cap7_svd.py`, `cap8_exemplos.py`, `cap9_koyna.py`, `cap9_modos.py` e `cap9_exemplos.py` fazem o
  mesmo para os últimos capítulos. O uso está no início de cada arquivo.
- `figuras_vol4.py` refaz as figuras dos Capítulos 2, 5 e 6, e `figura_koyna.py`, a do Capítulo 9. Precisam da Matplotlib.
- `resolve_xp.py` funciona com a NumPy ou com a CuPy. Não foi testado com a CuPy, por falta de uma placa gráfica.

Os tempos do livro foram medidos em um processador Xeon virtual de 4 núcleos, com 15 GB de memória, em dezembro de 2026.

## Outras linguagens

A partir da pasta `Codigos`:

| Arquivo | Como compilar ou executar |
|---|---|
| `c/resolve.c` | `cc c/resolve.c -llapacke -llapack -lblas -lm` |
| `c/resolve_eigen.cpp` | `c++ -I<pasta da Eigen> c/resolve_eigen.cpp` |
| `c/resolve_hypre.c` | `mpicc c/resolve_hypre.c -lHYPRE -lm` |
| `fortran/resolve.f90` | `gfortran fortran/resolve.f90 -llapack -lblas` |
| `fortran/resolve_scalapack.f90` | `mpifort -fallow-argument-mismatch fortran/resolve_scalapack.f90 -lscalapack -llapack -lblas`, e depois `mpiexec -n 4 ./a.out 5000 64` |
| `trilinos/resolve_muelu.cpp` | `mpicxx -std=c++17 -fopenmp trilinos/resolve_muelu.cpp` e as bibliotecas da Trilinos (muelu, belostpetra, belos, tpetra, xpetra, teuchos\*, kokkos\*); com a Trilinos 17, `-std=c++20` |
| `trilinos/koyna_muelu.cpp` | compila como o anterior; veja abaixo |
| `julia/compara.jl` | `julia julia/compara.jl` |
| `matlab/compara.m` | `octave matlab/compara.m` |

O programa `koyna_muelu.cpp` lê a matriz de um arquivo, que se grava com `python3 grava_matriz.py 14 k14.bin`, na pasta
`python`. Depois, `mpiexec -n 4 ./a.out k14.bin 6 0.02`.
