% Circulantes por FFT e Toeplitz por Levinson (Capítulo 4).
addpath('..');
x = resolve_circulante([4; -1; 0; -1], [1; 0; 0; 0]);
printf('circulante: 24*x = %s\n', mat2str(round(24*x'*1e10)/1e10));
z = cos((1:1024)'.^2);
printf('fft_recursiva x fft: %.1e\n', norm(fft_recursiva(z)-fft(z))/norm(z));
[x, beta] = levinson_toeplitz([2; -1; 0], [1; 1; 1]);
disp([x beta]);
printf('  s     kappa_2    Levinson (res, erro)   Cholesky (res, erro)\n');
n = 500;  xe = ones(n,1);
for s = [1 2 3 3.5]
  t = exp(-((0:n-1)' / s).^2);  T = toeplitz(t);  b = T*xe;
  x1 = levinson_toeplitz(t, b);
  G = cholesky_simples(T);
  x2 = subst_regressiva(G', subst_progressiva(G, b));
  res = @(x) norm(b - T*x) / (norm(T)*norm(x));
  er = @(x) norm(x - xe) / norm(xe);
  printf('%4.1f  %9.1e  %9.1e %9.1e   %9.1e %9.1e\n', s, cond(T), ...
         res(x1), er(x1), res(x2), er(x2));
end
