function y = prod_poisson3d(x, n)
% y = A*x, com A = poisson3d(n), sem guardar A.
  U = zeros(n+2, n+2, n+2);           % zeros na fronteira
  k = 2:n+1;
  U(k,k,k) = reshape(x, n, n, n);
  Y = 6*U(k,k,k) - U(k-1,k,k) - U(k+1,k,k) ...
      - U(k,k-1,k) - U(k,k+1,k) - U(k,k,k-1) - U(k,k,k+1);
  y = Y(:);
end
