function [a, b, Q] = tridiag_hous(A)
% Q'*A*Q = T simétrica tridiagonal, com diagonal a e
% subdiagonal b, por reflexões de Householder.
  n = size(A,1);  Q = eye(n);
  for k = 1:n-2
    i = k+1:n;
    [v, alfa] = householder(A(i,k));
    if any(v)
      beta = 2 / (v'*v);
      p = beta * (A(i,i)*v);
      w = p - (beta/2)*(p'*v)*v;
      A(i,i) = A(i,i) - v*w' - w*v';
      Q(:,i) = Q(:,i) - beta*(Q(:,i)*v)*v';
      A(k+1,k) = alfa;
    end
  end
  a = diag(A);  b = zeros(n-1,1);
  for k = 1:n-1, b(k) = A(k+1,k); end
end
