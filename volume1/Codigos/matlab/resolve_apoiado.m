function U = resolve_apoiado(K, F, m)
% Resolve K*U = F, com as m primeiras incógnitas nulas, por
% Cholesky esparsa, que respeita a banda. F pode ter várias
% colunas, uma para cada carregamento.
  G = chol(K(m+1:end, m+1:end), 'lower');   % uma vez
  U = zeros(size(F));
  U(m+1:end,:) = G' \ (G \ F(m+1:end,:));
end
