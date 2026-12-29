% Exemplo de refinamento iterativo (Capítulo 4).
addpath('..');
n = 60;
W = eye(n) - tril(ones(n), -1);  W(:,n) = 1;
x = ones(n,1);  b = W*x;
for passos = 0:2
  xc = refinamento(W, b, passos);
  printf('W_60, %d passo(s): erro = %.2g\n', passos, ...
         norm(xc - x)/norm(x));
end
for n = [8 12]
  H = hilb(n);  x = ones(n,1);  b = H*x;
  printf('H_%d: sem refinamento %.2g, com 1 passo %.2g\n', n, ...
         norm(resolve_plu(H,b) - x)/norm(x), ...
         norm(refinamento(H,b,1) - x)/norm(x));
end
