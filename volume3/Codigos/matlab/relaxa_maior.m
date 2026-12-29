function [x, r, k] = relaxa_maior(A, x, r, tol, kmax)
% Relaxação com a escolha de Southwell: corrige a
% coordenada com o maior r(i)^2/a(i,i).
  d = full(diag(A));  k = 0;  r0 = norm(r);
  while norm(r) > tol * r0 && k < kmax
    [~, i] = max(r.^2 ./ d);
    [x, r] = relaxa(A, x, r, i);
    k = k + 1;
  end
end
