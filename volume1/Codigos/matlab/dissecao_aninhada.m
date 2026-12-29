function p = dissecao_aninhada(V)
% Ordenação por dissecção aninhada de uma malha retangular;
% V(i,j): número do vértice na posição (i,j).
  if size(V,1) > size(V,2), V = V'; end
  n = size(V,2);
  if n <= 2
    p = V(:)';
  else
    m = ceil(n/2);                     % coluna separadora
    p = [dissecao_aninhada(V(:,1:m-1)), ...
         dissecao_aninhada(V(:,m+1:n)), V(:,m)'];
  end
end
