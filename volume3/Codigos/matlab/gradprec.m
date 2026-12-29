function [x, k] = gradprec(prod, resolve, b, x, tol, kmax)
% Gradientes conjugados precondicionados, resolve(r) = M\r.
  r = b - prod(x); z = resolve(r); p = z; rho = r'*z;
  for k = 0:kmax-1
    if norm(r) <= tol*norm(b), return, end
    q = prod(p); alfa = rho/(p'*q);
    x = x + alfa*p; r = r - alfa*q; z = resolve(r);
    antigo = rho; rho = r'*z; p = z + rho/antigo*p;
  end
  k = kmax;
end
