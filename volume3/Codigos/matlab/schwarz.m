function resolve = schwarz(A, conjuntos)
% Schwarz aditivo: conjuntos{i} são os índices do subdomínio i.
  G = cellfun(@(S) chol(full(A(S,S)), 'lower'), conjuntos, 'UniformOutput', false);
  resolve = @(r) aplica(r, conjuntos, G);
end

function z = aplica(r, conjuntos, G)
  z = zeros(size(r));
  for i = 1:numel(G)
    S = conjuntos{i}; z(S) = z(S) + G{i}'\(G{i}\r(S));
  end
end
