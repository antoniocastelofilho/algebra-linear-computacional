% Atualização dos fatores QR e de Cholesky (Capítulo 4).
addpath('..');
A = [1 0 1; 1 1 2; 1 2 4];                % (A b) da reta
G = cholesky_simples(A'*A);
R = chol_soma(G, [1; 3; 5])';             % novo ponto (3,5)
x = subst_regressiva(R(1:2,1:2), R(1:2,3));
printf('reta com o ponto novo: c = %.4f, d = %.4f, residuo^2 = %.4f\n', ...
       x(1), x(2), R(3,3)^2);
G1 = chol_subtrai(R', [1; 3; 5]);
printf('retirando o ponto: ||G1 - G|| = %.1e\n', norm(G1 - G));
% Muitas atualizações seguidas
n = 50;  k = (1:n)';  A = 1 ./ (k + k' - 1) + eye(n);
[Q, R] = qr_householder(A);  B = A;
for j = 1:1000
  u = cos(j*k) / n;  v = sin(j*k + 1) / n;
  [Q, R] = qr_posto1(Q, R, u, v);  B = B + u*v';
end
printf('1000 atualizacoes: ||B-QR||/||B|| = %.1e, ||I-Q''Q|| = %.1e\n', ...
       norm(B - Q*R)/norm(B), norm(eye(n) - Q'*Q));
