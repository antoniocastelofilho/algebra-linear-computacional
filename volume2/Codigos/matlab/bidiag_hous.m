function [d, f, U, V] = bidiag_hous(A)
% U'*A*V = B bidiagonal superior (diagonal d e
% sobrediagonal f); dimensão m x n, com m >= n.
  [m, n] = size(A);  U = eye(m);  V = eye(n);
  for k = 1:n
    i = k:m;  [v, alfa] = householder(A(i,k));
    if any(v)
      b = 2/(v'*v);
      A(i,k:n) = A(i,k:n) - b * v * (v'*A(i,k:n));
      U(:,i) = U(:,i) - b * (U(:,i)*v) * v';
      A(k,k) = alfa;
    end
    if k < n
      j = k+1:n;  [v, alfa] = householder(A(k,j)');
      if any(v)
        b = 2/(v'*v);
        A(k:m,j) = A(k:m,j) - b * (A(k:m,j)*v) * v';
        V(:,j) = V(:,j) - b * (V(:,j)*v) * v';
        A(k,k+1) = alfa;
      end
    end
  end
  d = zeros(n,1);  f = zeros(n-1,1);
  for k = 1:n, d(k) = A(k,k); end
  for k = 1:n-1, f(k) = A(k,k+1); end
end
