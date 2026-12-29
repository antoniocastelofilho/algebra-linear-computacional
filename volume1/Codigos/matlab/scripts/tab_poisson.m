% Exemplo da equação de Poisson e tabela de ordenações (Capítulo 5).
addpath('..');
f = @(x, y) 2*pi^2 * sin(pi*x) .* sin(pi*y);
printf('  n     N    erro max   erro/h^2\n');
for n = [10 20 40 80]
  h = 1/(n+1);  t = (1:n)'*h;  [X, Y] = ndgrid(t, t);
  U = poisson2d(f, n);
  err = max(max(abs(U - sin(pi*X).*sin(pi*Y))));
  printf('%3d  %5d  %9.2e  %6.2f\n', n, n^2, err, err/h^2);
end
U = poisson2d(f, 80);  V = poisson_rapida(f, 80);
printf('poisson_rapida, n = 80: diferenca maxima = %.1e\n', max(max(abs(U-V))));
n = 1023;  h = 1/(n+1);  t = (1:n)'*h;  [X, Y] = ndgrid(t, t);
err = max(max(abs(poisson_rapida(f, n) - sin(pi*X).*sin(pi*Y))));
printf('poisson_rapida, n = %d: erro max = %.2e, erro/h^2 = %.2f\n', n, err, err/h^2);
n = 20;  e = ones(n,1);
T = spdiags([-e 2*e -e], -1:1, n, n);  I = speye(n);
A = kron(I, T) + kron(T, I);  N = n^2;
rand('seed', 1);  q = randperm(N);  p = symamd(A);
printf('\nnnz(tril(A)) = %d, banda: %d posicoes\n', ...
       nnz(tril(A)), N*(n+1) - n*(n+1)/2);
printf('natural %d, aleatoria %d, symamd %d\n', ...
       nnz(chol(A,'lower')), nnz(chol(A(q,q),'lower')), ...
       nnz(chol(A(p,p),'lower')));
