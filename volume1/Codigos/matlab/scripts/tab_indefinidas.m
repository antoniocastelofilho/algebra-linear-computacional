% Matrizes simétricas indefinidas (Capítulo 4).
addpath('..');
% Matriz do exemplo do pivô pequeno
A = [1e-20 1; 1 1];  [L, D, p] = ldlt_bk(A)
x = resolve_ldlt(A, [1; 2])
% Matriz das distâncias a_{i,j} = |i-j|
printf('   n   n+   n-  2x2   max|L|   fatoracao    residuo   erro\n');
for n = [10 100 400]
  A = abs((1:n)' - (1:n));  x = ones(n,1);  b = A*x;
  [L, D, p] = ldlt_bk(A);  e = eig(D);
  xc = resolve_ldlt(A, b);
  printf('%4d %4d %4d %4d  %7.2f  %9.1e  %9.1e  %9.1e\n', n, ...
         sum(e > 0), sum(e < 0), sum(diag(D,-1) ~= 0), ...
         max(max(abs(L))), norm(A(p,p) - L*D*L')/norm(A), ...
         norm(b - A*xc)/(norm(A)*norm(xc)), norm(xc - x)/norm(x));
end
% Efeito de uma diagonal pequena: A = |i-j| + delta*I, n = 100
printf('  delta   sem pivot.  Bunch-Kaufman   PA = LU\n');
n = 100;  x = ones(n,1);
for delta = [1e-2 1e-6 1e-10]
  A = abs((1:n)' - (1:n)) + delta * eye(n);  b = A*x;
  F = lu_simples(A);
  x1 = subst_regressiva(triu(F), ...
         subst_progressiva(tril(F,-1) + eye(n), b));
  x2 = resolve_ldlt(A, b);  x3 = resolve_plu(A, b);
  printf('%8.0e  %9.1e  %9.1e  %9.1e   kappa_2 = %.1e\n', delta, ...
         norm(x1-x)/norm(x), norm(x2-x)/norm(x), ...
         norm(x3-x)/norm(x), cond(A));
end
