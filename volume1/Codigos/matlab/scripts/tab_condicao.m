% Escalamento e estimativa de kappa_1 (Capítulo 4).
addpath('..');
M = 1e20;  A = [1 M; 1 1];  b = [M; 2];
printf('sem escalamento:\n');  disp(resolve_plu(A, b)');
[B, d] = equilibra(A);
printf('com escalamento:\n');  disp(resolve_plu(B, d .* b)');
printf('kappa_inf: A = %.1e, B = %.2f\n', ...
       (1+M)*(1+M)/(M-1), cond(B, inf));
n = 60;  T = eye(n) - triu(ones(n), 1);
W = eye(n) - tril(ones(n), -1);  W(:,n) = 1;
F = abs((1:100)' - (1:100));
V = linspace(0, 1, 12)' .^ (0:11);
nomes = {'T_60', 'W_60', 'H_4', 'H_8', 'H_12', 'distancias', 'Vandermonde'};
mats = {T, W, hilb(4), hilb(8), hilb(12), F, V};
Ti = eye(n);                       % inversas conhecidas: T_60
for k = 1:n-1, Ti = Ti + 2^(k-1) * diag(ones(n-k,1), k); end
invs = {Ti, inv(W), invhilb(4), invhilb(8), invhilb(12), ...
        inv(F), inv(V)};           % e matrizes de Hilbert
for i = 1:7
  A = mats{i};  [L, U, p] = lu_pivo(A);
  c = estima_cond1(A, L, U, p);  e = norm(A,1)*norm(invs{i},1);
  printf('%-12s kappa_1 = %9.2e  estimativa = %9.2e  razao = %.3f\n', ...
         nomes{i}, e, c, c/e);
end
