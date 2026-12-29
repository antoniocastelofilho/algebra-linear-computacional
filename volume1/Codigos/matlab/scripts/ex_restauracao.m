% Restauração de um sinal e de uma imagem borrados (Capítulo 5).
addpath('..');  randn('seed', 1);
% Sinal: matriz de Toeplitz, (T + mu*I)*x = b por Levinson
n = 200;  s = (1:n)' / n;  k = (0:n-1)';
x = double(s > 0.2 & s < 0.4) + (s > 0.55 & s < 0.9) .* sin(pi*(s-0.55)/0.35).^2;
t = exp(-k.^2 / (2*2^2));  t = t / (t(1) + 2*sum(t(2:end)));
T = toeplitz(t);  eps_ = 1e-3 * randn(n,1);  b = T*x + eps_;
printf('sinal borrado: erro = %.3f\n', norm(b-x)/norm(x));
printf('sinal: kappa_2(T) = %.1e, ruido relativo = %.1e\n', cond(T), ...
       norm(eps_)/norm(T*x));
for mu = [0 1e-3 5e-3 1e-2 3e-2 1e-1]
  tm = t;  tm(1) = t(1) + mu;  y = levinson_toeplitz(tm, b);
  printf('mu = %.0e: erro = %.1e, residuo = %.1e\n', mu, ...
         norm(y-x)/norm(x), norm(b-T*y));
end
printf('norma do ruido = %.1e\n', norm(eps_));
% Imagem: borramento circulante nas linhas e nas colunas
n = 200;  [J, I] = meshgrid(1:n, 1:n);
A = 0.5 + 0.3 * sin(2*pi*4*J/n) .* sin(2*pi*3.5*I/n);
A((J-100).^2 + (I-100).^2 <= 50^2) = 0.9;  A(21:80,136:175) = 0.1;
d = min(0:n-1, n:-1:1)';  c = exp(-d.^2 / (2*1.5^2));  c = c / sum(c);
C = toeplitz(c);  R = 1e-3 * randn(n);  B = C*A*C' + R;
printf('imagem: kappa_2 = %.1e, ruido relativo = %.1e\n', cond(C)^2, ...
       norm(R,'fro')/norm(B,'fro'));
printf('borrada: erro = %.3f\n', norm(B-A,'fro')/norm(A,'fro'));
for mu = [0 1e-3 1e-2 3e-2 1e-1]
  X = restaura_imagem(B, c, mu);
  printf('mu = %.0e: erro = %.3g, residuo = %.3g\n', mu, ...
         norm(X-A,'fro')/norm(A,'fro'), norm(C*X*C'-B,'fro'));
end
printf('norma do ruido = %.3g\n', norm(R,'fro'));
g = @(X) uint8(255 * min(max(X, 0), 1));
imwrite(g(B), '../../../Figuras/borrada.png');
imwrite(g(restaura_imagem(B, c, 0)), '../../../Figuras/restaurada_0.png');
imwrite(g(restaura_imagem(B, c, 3e-2)), '../../../Figuras/restaurada_mu.png');
