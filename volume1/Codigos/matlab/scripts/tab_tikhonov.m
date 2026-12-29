% Restrições de igualdade e regularização de Tikhonov (Cap. 4).
addpath('..');
A = [1 0; 1 1; 1 2];  b = [1; 2; 4];  C = [1 1];  d = 2;
printf('com restricao:\n');  disp(mq_restricoes(A, b, C, d)');
K = [A'*A C'; C 0];
printf('sistema de Lagrange:\n');
disp(resolve_ldlt(K, [A'*b; d])');
n = 12;  H = hilb(n);  x = ones(n,1);
b = H*x + 1e-6 * (-1).^(1:n)';            % dados com ruído
[U, S, V] = svd(H);  s = diag(S);
printf('  mu       kappa_2    erro       residuo    ||x||\n');
for mu = [0 1e-10 1e-8 1e-6 1e-4 1e-2 1]
  if mu == 0, xm = resolve_plu(H, b); else, xm = tikhonov(H, b, mu); end
  printf('%8.0e  %9.2e  %9.2e  %9.2e  %9.2e\n', mu, ...
         sqrt((s(1)^2 + mu^2)/(s(n)^2 + mu^2)), ...
         norm(xm - x)/norm(x), norm(b - H*xm), norm(xm));
end
