function [lambda, x, k] = iter_rayleigh(A, x, tol, kmax)
% Iteração com o quociente de Rayleigh como translação.
  n = size(A,1);  x = x / norm(x);
  for k = 1:kmax
    y = A*x;  lambda = x'*y;
    if norm(y - lambda*x) <= tol*norm(A,1), return; end
    z = (A - lambda*eye(n)) \ x;  x = z / norm(z);
  end
end
