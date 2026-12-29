function [u, total] = calor(A, u, tau, passos, resolve, tol)
% Equação do calor u' = -A*u por Euler implícito e GC.
  B = speye(numel(u)) + tau*A; total = 0;
  for j = 1:passos
    [u, k] = gradprec(@(p) B*p, resolve, u, u, tol, 1000);
    total = total + k;
  end
end
