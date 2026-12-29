function [P, T] = malha_barragem(n)
% Malha da seção de Koyna: 3n camadas de n quadriláteros, cada um
% dividido em dois triângulos. P tem os pontos, numerados por
% linhas a partir da base, e T os vértices de cada triângulo.
  y = [linspace(0, 66.5, 2*n+1), linspace(66.5, 103, n+1)];
  y(2*n+2) = [];
  b = interp1([0 66.5 103], [70 19.25 14.8], y);
  x = (0:n)' * b / n;
  P = [x(:), kron(y(:), ones(n+1,1))];
  i = (1:3*n*(n+1))';
  i = i(mod(i, n+1) ~= 0);     % cantos inferiores esquerdos
  T = [i, i+1, i+n+2; i, i+n+2, i+n+1];
end
