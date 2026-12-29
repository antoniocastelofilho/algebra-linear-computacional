function niveis = hierarquia_rigida(A, V, m, minimo)
% Níveis do multigrid em que cada P reproduz as colunas de V no seu nível.
  niveis = {};
  while size(A,1) > minimo
    [P, V] = interp_rigida(A, V, m);
    niveis(end+1,:) = {A, P}; A = P'*A*P; m = size(V,2);
  end
  niveis(end+1,:) = {full(A), []};
end
