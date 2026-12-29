function [x, k] = bicgstab(prod, b, x, tol, kmax)
% BiCGSTAB para A*x = b, com prod(p) = A*p.
  r = b - prod(x); w = r; p = r; rho = w'*r;
  for k = 0:kmax-1
    if norm(r) <= tol*norm(b), return, end
    q = prod(p); alfa = rho/(w'*q); s = r - alfa*q;
    if norm(s) <= tol*norm(b), x = x + alfa*p; k = k + 1; return, end
    t = prod(s); omega = (t'*s)/(t'*t);
    x = x + alfa*p + omega*s; r = s - omega*t;
    antigo = rho; rho = w'*r;
    p = r + (rho/antigo)*(alfa/omega)*(p - omega*q);
  end
  k = kmax;
end
