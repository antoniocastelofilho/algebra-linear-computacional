function [lambda, x, k] = iter_inversa(A, tau, x, tol, kmax)
% Iteração inversa com translação tau fixa: uma única
% decomposição P*(A - tau*I) = L*U.
  n = size(A,1);  [L, U, P] = lu(A - tau*eye(n));
  x = x / norm(x);
  for k = 1:kmax
    z = U \ (L \ (P*x));  x = z / norm(z);
    y = A*x;  lambda = x'*y;
    if norm(y - lambda*x) <= tol*norm(A,1), return; end
  end
end
