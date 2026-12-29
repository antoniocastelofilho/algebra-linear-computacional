function p = grau_minimo(A)
% Ordenação de grau mínimo: elimina, a cada passo, o vértice
% com menos vizinhos no grafo de eliminação.
  S = full(A ~= 0);  n = size(S,1);  p = zeros(1,n);
  g = sum(S, 1);                       % grau + 1
  for k = 1:n
    [~, j] = min(g);  p(k) = j;
    v = find(S(:,j));  v = v(v ~= j);
    S(v,v) = true;  S(j,:) = false;  S(:,j) = false;
    g(v) = sum(S(:,v), 1);  g(j) = Inf;
  end
end
