program solve
  implicit none
  integer, parameter :: n = 3
  double precision :: A(n,n), b(n)
  integer :: p(n), info
  external :: dgesv
  ! memory is filled by columns
  A = reshape([4d0, 1d0, 0d0,  &
               1d0, 4d0, 1d0,  &
               0d0, 1d0, 4d0], [n, n])
  b = [5d0, 6d0, 5d0]
  call dgesv(n, 1, A, n, p, b, n, info)
  if (info /= 0) stop "dgesv failed"
  print *, b                      ! the solution is in b
end program
