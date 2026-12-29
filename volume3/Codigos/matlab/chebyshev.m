function [x, k] = chebyshev(prod, resolve, b, rho, tol, kmax)
% Aceleração de Chebyshev de x + M\r, a partir de x = 0.
% Autovalores de I - M\A em [-rho, rho].
  y = zeros(size(b)); x = resolve(b); omega = 2;
  for k = 1:kmax
    r = b - prod(x);
    if norm(r) <= tol*norm(b), return, end
    omega = 1 / (1 - rho^2*omega/4);
    z = y + omega*(x + resolve(r) - y);
    y = x; x = z;
  end
end
