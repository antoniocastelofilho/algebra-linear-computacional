function [x, k] = minres(prod, b, tol, kmax)
% MINRES para A*x = b, A simétrica, prod(q) = A*q, x_0 = 0.
  x = zeros(size(b)); q0 = x; d0 = x; d1 = x;
  g = norm(b); q = b/g; alvo = tol*g; beta = 0;
  c0 = 1; s0 = 0; c = 1; s = 0;
  for k = 0:kmax-1
    if abs(g) <= alvo, return, end
    v = prod(q) - beta*q0; alfa = q'*v; v = v - alfa*q; prox = norm(v);
    t3 = s0*beta; t2 = c*c0*beta + s*alfa; t1 = c*alfa - s*c0*beta;
    c0 = c; s0 = s; rho = hypot(t1, prox); c = t1/rho; s = prox/rho;
    d = (q - t2*d1 - t3*d0)/rho; d0 = d1; d1 = d;
    x = x + c*g*d1; g = -s*g;
    if prox > 0, q0 = q; q = v/prox; end
    beta = prox;
  end
  k = kmax;
end
