function [x, k] = pagerank_potencia(L, alfa, tol)
% PageRank pelo método da potência, com L esparsa e
% L(i,j) = 1 se j aponta para i.
  n = size(L,1);  c = full(sum(L,1))';
  s = c == 0;  c(s) = 1;             % páginas sem links
  x = ones(n,1)/n;
  for k = 1:1000
    y = alfa * (L*(x./c));
    y = y + (1 - sum(y))/n;          % saltos
    d = norm(y - x, 1);  x = y;
    if d <= tol*(1 - alfa)/alfa, return; end
  end
end
