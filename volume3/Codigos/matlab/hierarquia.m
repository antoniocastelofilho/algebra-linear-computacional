function niveis = hierarquia(A, constroi, minimo)
% Níveis do multigrid: linhas {A, P}, com P = constroi(A).
  niveis = {};
  while size(A,1) > minimo
    P = constroi(A);
    if size(P,2) == size(A,1), break, end   % não diminuiu
    niveis(end+1,:) = {A, P}; A = P'*A*P;
  end
  niveis(end+1,:) = {full(A), []};
end
