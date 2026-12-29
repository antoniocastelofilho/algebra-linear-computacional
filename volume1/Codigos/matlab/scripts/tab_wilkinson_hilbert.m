% Exemplos 4.x: crescimento na matriz de Wilkinson W_n e
% condicionamento da matriz de Hilbert (Capítulo 4).
addpath('..');
n = 60;
W = eye(n) - tril(ones(n), -1);  W(:,n) = 1;
x = ones(n,1);  b = W*x;
xc = resolve_plu(W, b);
printf('W_%d: kappa_2 = %.1f, erro relativo = %.2g\n', ...
       n, cond(W), norm(xc - x)/norm(x));
printf('\n  n   kappa_2      erro       residuo\n');
for n = [4 8 12]
  H = hilb(n);  x = ones(n,1);  b = H*x;
  xc = resolve_plu(H, b);
  printf('%3d  %9.2e  %9.2e  %9.2e\n', n, cond(H), ...
         norm(xc - x)/norm(x), ...
         norm(b - H*xc)/(norm(H)*norm(xc)));
end
