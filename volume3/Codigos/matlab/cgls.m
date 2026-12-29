function [x, k] = cgls(prod, prodt, b, tol, kmax)
% Gradientes conjugados em A'*A*x = A'*b, sem formar A'*A.
  r = b; s = prodt(r); x = 0*s; p = s; rho = s'*s; alvo = tol*sqrt(rho);
  for k = 0:kmax-1
    if sqrt(rho) <= alvo, return, end
    q = prod(p); alfa = rho/(q'*q);
    x = x + alfa*p; r = r - alfa*q; s = prodt(r);
    antigo = rho; rho = s'*s; p = s + rho/antigo*p;
  end
  k = kmax;
end
