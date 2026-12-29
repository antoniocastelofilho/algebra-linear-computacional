function [x, normas] = newton_picard(residuo, matriz, resolve, x, np, tol)
% R(x) = 0 por correções: np passos de Picard e depois Newton.
  r = residuo(x); normas = norm(r);
  while normas(end) > tol*normas(1) && length(normas) < 30
    J = matriz(x, length(normas) > np);
    x = x - resolve(J, r); r = residuo(x);
    normas(end+1) = norm(r);
  end
end
