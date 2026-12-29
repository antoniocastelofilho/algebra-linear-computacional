function [lambda, x, k] = potencia(A, x, tol, kmax)
% Método da potência. Para quando ||A*x - lambda*x|| é
% menor que tol*|lambda|.
  x = x / norm(x);
  for k = 1:kmax
    y = A*x;  lambda = x'*y;
    if norm(y - lambda*x) <= tol*abs(lambda), return; end
    x = y / norm(y);
  end
end
