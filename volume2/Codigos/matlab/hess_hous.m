function [H, Q] = hess_hous(A)
% H = Q'*A*Q Hessenberg superior, por Householder.
  n = size(A,1);  Q = eye(n);
  for k = 1:n-2
    [v, alfa] = householder(A(k+1:n,k));
    [A, Q] = semel_hous(A, Q, v, k+1:n, k, n);
    A(k+1,k) = alfa;  A(k+2:n,k) = 0;
  end
  H = A;
end
