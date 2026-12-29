% Barragem de Koyna no terremoto (Capítulo 8).
addpath('..');
Y = 31027e3;  nu = 0.15;  n = 16;
C = Y/(1-nu^2) * [1 nu 0; nu 1 0; 0 0 (1-nu)/2];
[P, T] = malha_barragem(n);  b = 2*(n+1);
K = monta_rigidez(P, T, C);  m = massa_malha(P, T, 2.643);
A = K(b+1:end, b+1:end);  mb = m(b+1:end);  N = length(mb);
M = spdiags(mb, 0, N, N);
[lam, X] = inverte_desloca(A, M, 0, 10, 30);
[lam, i] = sort(lam);  X = X(:,i);  om = sqrt(lam);
r = repmat([1; 0], N/2, 1);
Sa = @(w) 0.49*9.81*min(min(1 + 15*2*pi./w, 2.5), w/(2*pi));
[D, gam] = resposta_espectral(om, X, mb, r, Sa);
S = tensoes_malha(P, T, C, [zeros(b,10); D]);
s = sqrt(sum(squeeze(S(2,:,:)).^2, 2)) / 1000;
printf('omega =');  printf(' %.2f', om(1:4));
printf('\nmassa (%%) =');  printf(' %.1f', 100*gam(1:4).^2/sum(mb(1:2:end)));
printf('\nmaior sigma_y do sismo: %.2f MPa\n', max(s));
