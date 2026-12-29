function [x, k] = pagerank_gs(P, alfa, tol, kmax)
% PageRank por Gauss-Seidel em (I - alfa*P)*y = 1.
  n = size(P,1); A = speye(n) - alfa*P; M = tril(A); y = ones(n,1);
  for k = 0:kmax
    r = 1 - A*y;
    if norm(r,1) <= tol*n || k == kmax, break, end
    y = y + M\r;
  end
  x = y/sum(y);
end
