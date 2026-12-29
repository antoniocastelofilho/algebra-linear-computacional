function [x, normas] = gmres_m(prod, b, x, m, tol, kmax)
% GMRES(m): recomeça a cada m passos, até tol ou kmax produtos.
  normas = norm(b - prod(x));
  while normas(end) > tol*norm(b) && numel(normas) <= kmax
    [x, h] = gmres(prod, b, x, m, tol);
    normas = [normas(1:end-1), h(:)'];
  end
end
