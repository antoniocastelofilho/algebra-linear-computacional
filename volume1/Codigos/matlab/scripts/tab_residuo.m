% Sensibilidade de mínimos quadrados ao resíduo e solução de norma
% mínima (Capítulo 4).
addpath('..');
k = (0:8)';  t = 20 + k;  A = t.^(0:3);  x = ones(4,1);
w = (-1).^k .* arrayfun(@(j) nchoosek(8,j), k);    % A'*w = 0, exato
K = cond(A);  u = eps/2;  G = cholesky_simples(A'*A);
printf('kappa_2 = %.1e, kappa*u = %.1e, kappa^2*u = %.1e\n', K, K*u, K^2*u);
for theta = [0 1e2 1e3 1e4]
  b = A*x + theta*w;                               % exato
  xq = mq_householder(A, b);
  xn = subst_regressiva(G', subst_progressiva(G, A'*b));
  printf('theta = %5d: razao = %.1e, QR = %.1e, normais = %.1e\n', ...
         theta, norm(theta*w)/(norm(A)*norm(x)), ...
         norm(xq-x)/norm(x), norm(xn-x)/norm(x));
end
A = [3 0 4; 5 3 0];  b = [25; 40];  z = norma_minima(A, b);
printf('norma minima: %s, dif. para pinv = %.1e\n', mat2str(z',6), ...
       norm(z - pinv(A)*b));
[Q, R, p] = qr_pivo_colunas([0 5])                 % m < n
