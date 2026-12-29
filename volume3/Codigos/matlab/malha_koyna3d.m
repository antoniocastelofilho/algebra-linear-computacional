function [P, T] = malha_koyna3d(n)
% Trecho de 100 m da barragem de Koyna sobre um bloco de rocha.
% P tem as coordenadas x, y (altura) e z; T, os 8 vértices de cada tijolo.
  h = 70/n; k1 = round(66.5/h); k2 = round(36.5/h); m = round(100/h);
  x = h*(-n:2*n); y = [h*(-n:-1), linspace(0,66.5,k1+1), linspace(66.5,103,k2+1)];
  y(n+k1+2) = []; z = linspace(0, 100, m+1);
  [z, x, y] = ndgrid(z, x, y);
  b = 70*ones(size(y)); a = y > 0; b(a) = interp1([0 66.5 103], [70 19.25 14.8], y(a));
  P = [x(:).*b(:)/70, y(:), z(:)];
  c = reshape(1:numel(x), size(x)); c = c(1:end-1,1:end-1,1:end-1);
  [~, i, j] = ndgrid(1:size(c,1), 1:size(c,2), 1:size(c,3));
  c = c(j <= n | (i > n & i <= 2*n)); dx = m+1; dy = (3*n+1)*(m+1);
  T = c(:) + [0 dx dy dx+dy, 1 1+dx 1+dy 1+dx+dy];
  [usados, ~, t] = unique(T(:)); P = P(usados,:); T = reshape(t, [], 8);
end
