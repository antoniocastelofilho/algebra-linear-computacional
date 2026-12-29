! Solves A x = b, with A full of order n divided in blocks
! among the processes, by the routine pdgesv of ScaLAPACK.
program solve_scalapack
  use mpi
  implicit none
  integer, parameter :: dp = kind(1d0)
  integer :: n, nb, p, np, nl, nc, ictxt, il, ic, ml, mc
  integer :: info, dA(9), db(9), q
  integer, allocatable :: ipiv(:), seed(:)
  real(dp), allocatable :: A(:,:), A0(:,:), b(:,:), b0(:,:)
  real(dp) :: t, nr, na, nx, w(1)
  character(16) :: arg
  integer, external :: numroc
  real(dp), external :: pdlange

  call get_command_argument(1, arg); read (arg, *) n
  call get_command_argument(2, arg); read (arg, *) nb
  call blacs_pinfo(p, np)

  ! process grid, as square as possible
  nl = int(sqrt(real(np)))
  do while (mod(np, nl) /= 0)
     nl = nl - 1
  end do
  nc = np/nl
  if (command_argument_count() == 4) then
     call get_command_argument(3, arg); read (arg, *) nl
     call get_command_argument(4, arg); read (arg, *) nc
  end if

  ! start of the excerpt in the book
  call blacs_get(-1, 0, ictxt)
  call blacs_gridinit(ictxt, 'Row', nl, nc)
  call blacs_gridinfo(ictxt, nl, nc, il, ic)
  ml = numroc(n, nb, il, 0, nl)     ! rows here
  mc = numroc(n, nb, ic, 0, nc)     ! columns here
  call descinit(dA, n, n, nb, nb, 0, 0, ictxt, &
                max(1,ml), info)
  call descinit(db, n, 1, nb, nb, 0, 0, ictxt, &
                max(1,ml), info)
  allocate (A(ml, mc), b(ml, 1), ipiv(ml + nb))
  ! end of the excerpt in the book

  call random_seed(size=q)
  allocate (seed(q)); seed = 1 + p
  call random_seed(put=seed)
  call random_number(A); call random_number(b)
  A = A - 0.5_dp
  A0 = A; b0 = b
  call blacs_barrier(ictxt, 'All')
  t = mpi_wtime()
  call pdgesv(n, 1, A, 1, 1, dA, ipiv, b, 1, 1, db, info)
  call blacs_barrier(ictxt, 'All')
  t = mpi_wtime() - t

  na = pdlange('F', n, n, A0, 1, 1, dA, w)
  nx = pdlange('F', n, 1, b, 1, 1, db, w)
  call pdgemv('N', n, n, -1._dp, A0, 1, 1, dA, b, 1, 1, db, 1, &
              1._dp, b0, 1, 1, db, 1)
  nr = pdlange('F', n, 1, b0, 1, 1, db, w)
  if (p == 0) print '(a,i0,a,i0,a,i0,a,i0,a,f7.2,a,es8.1,a,i0)', &
     'n = ', n, ', blocks of ', nb, ', grid ', nl, ' x ', nc, &
     ', time ', t, ' s, backward error ', nr/(na*nx), &
     ', info = ', info
  call blacs_gridexit(ictxt)
  call blacs_exit(0)
end program
