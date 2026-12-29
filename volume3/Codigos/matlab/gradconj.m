function [x, k] = gradconj(prod, b, x, tol, kmax)
% Gradientes conjugados, A positivo-definida, prod(p) = A*p.
  r = b - prod(x); p = r; rho = r'*r;
  for k = 0:kmax-1
    if sqrt(rho) <= tol*norm(b), return, end
    q = prod(p); alfa = rho / (p'*q);
    x = x + alfa*p; r = r - alfa*q;
    antigo = rho; rho = r'*r;
    p = r + rho/antigo*p;
  end
  k = kmax;
end
