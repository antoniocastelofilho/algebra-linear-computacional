function [x, k] = minres_prec(prod, resolve, b, tol, kmax)
% MINRES precondicionado, x_0 = 0, prod(z) = A*z, resolve(r) = M\r.
  x = zeros(size(b)); q0 = x; d0 = x; d1 = x; k = 0;
  z = resolve(b); g = sqrt(b'*z); alvo = tol*g; beta = 0;
  if g == 0, return, end
  q = b/g; z = z/g; c0 = 1; s0 = 0; c = 1; s = 0;
  for k = 0:kmax-1
    if abs(g) <= alvo, return, end
    v = prod(z) - beta*q0; alfa = z'*v; v = v - alfa*q;
    y = resolve(v); prox = sqrt(max(v'*y, 0));
    t3 = s0*beta; t2 = c*c0*beta + s*alfa; t1 = c*alfa - s*c0*beta;
    c0 = c; s0 = s; rho = hypot(t1, prox); c = t1/rho; s = prox/rho;
    d = (z - t2*d1 - t3*d0)/rho; d0 = d1; d1 = d;
    x = x + c*g*d1; g = -s*g;
    if prox > 0, q0 = q; q = v/prox; z = y/prox; end
    beta = prox;
  end
  k = kmax;
end
