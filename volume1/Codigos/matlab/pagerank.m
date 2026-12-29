function x = pagerank(L, alfa)
% PageRank do grafo com L(i,j) = 1 se j aponta para i.
% Resolve (I - alfa*P) x = (1-alfa)/n * 1,
% com P estocástica por colunas.
  n = size(L,1);  P = zeros(n);
  for j = 1:n
    s = sum(L(:,j));
    if s > 0
      P(:,j) = L(:,j) / s;     % segue um link de j
    else
      P(:,j) = 1/n;            % sem links: salta
    end
  end
  A = eye(n) - alfa * P;       % dominante por colunas
  b = (1-alfa)/n * ones(n,1);
  x = resolve_plu(A, b);
end
