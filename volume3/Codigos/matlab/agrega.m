function ag = agrega(S)
% Número do agregado de cada ponto.
  n = size(S,1); St = S'; ag = zeros(n,1); m = 0;
  for i = 1:n
    v = find(St(:,i)); if all(ag([i;v]) == 0), m = m+1; ag([i;v]) = m; end
  end
  antes = ag;
  for i = find(ag == 0)'
    v = antes(find(St(:,i))); v = v(v > 0); if ~isempty(v), ag(i) = v(1); end
  end
  for i = 1:n
    if ag(i) == 0
      v = find(St(:,i)); m = m+1; ag([i; v(ag(v) == 0)]) = m;
    end
  end
end
