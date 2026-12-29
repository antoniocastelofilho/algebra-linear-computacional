program resolve
  implicit none
  integer, parameter :: n = 3
  double precision :: A(n,n), b(n)
  integer :: p(n), info
  external :: dgesv
  ! a memória é preenchida por colunas
  A = reshape([4d0, 1d0, 0d0,  &
               1d0, 4d0, 1d0,  &
               0d0, 1d0, 4d0], [n, n])
  b = [5d0, 6d0, 5d0]
  call dgesv(n, 1, A, n, p, b, n, info)
  if (info /= 0) stop "dgesv falhou"
  print *, b                      ! a solução fica em b
end program
