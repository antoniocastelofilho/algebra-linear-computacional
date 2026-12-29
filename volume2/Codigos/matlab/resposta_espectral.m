function [D, gam] = resposta_espectral(om, X, m, r, Sa)
% Deslocamentos máximos de cada modo, um por coluna, quando a base
% se move na direção r. X'*M*X = I, com M = diag(m), e Sa(w) é o
% espectro de resposta. Devolve também os fatores de participação.
  gam = X' * (m .* r);
  q = gam .* Sa(om) ./ om.^2;
  D = X * diag(q);             % q_j x_j na coluna j
end
