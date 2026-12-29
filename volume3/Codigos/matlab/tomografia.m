function A = tomografia(n, angulos, m)
% Matriz da tomografia: imagem n x n (por linhas), m raios por ângulo.
  t = linspace(-0.75, 0.75, 4*n)*n; s = ((0:m-1) + 0.5 - m/2)*n/m;
  [T, S] = meshgrid(t, s); [~, R] = meshgrid(t, 1:m);
  L = []; C = [];
  for k = 1:numel(angulos)
    a = angulos(k);
    j = floor(S*cos(a) - T*sin(a) + n/2); i = floor(S*sin(a) + T*cos(a) + n/2);
    ok = i >= 0 & i < n & j >= 0 & j < n;
    L = [L; R(ok) + (k-1)*m]; C = [C; i(ok)*n + j(ok) + 1];
  end
  A = sparse(L, C, t(2) - t(1), m*numel(angulos), n^2);
end
