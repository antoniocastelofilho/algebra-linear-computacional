% Testes de prec_sela, schur_lsc e newton_picard (Seção 9.7).
addpath(fileparts(fileparts(mfilename('fullpath'))));
rand('seed', 1); randn('seed', 1);
n = 40; m = 12; F = 4*eye(n) + 0.3*randn(n); B = randn(m,n); S = B*(F\B');
K = [F B'; B zeros(m)]; b = randn(n+m,1);
for s = [1 -1]                    % dois passos com o complemento exato
  M = prec_sela(@(r) F\r, @(r) s*(S\r), B);
  [y, h] = gmres(@(v) K*M(v), b, 0*b, 10, 1e-9);
  assert(length(h) == 3 && norm(K*M(y) - b) < 1e-8*norm(b));
end
[Q, R] = qr(randn(n)); B = Q(:,1:m)';   % F B' = B' X: o comutador é exato
F = Q*[diag(1+rand(m,1)) randn(m,n-m); zeros(n-m,m) 2*eye(n-m)]*Q';
r = randn(m,1); L = schur_lsc(sparse(F), sparse(B), ones(n,1));
assert(norm(L(r) - (B*(F\B'))\r) < 1e-10*norm(r));
A = 4*eye(5) + 0.1*randn(5); c = ones(5,1);     % R(x) = Ax + x.^2 - c
R = @(x) A*x + x.^2 - c; J = @(x, newton) A + (1+newton)*diag(x);
[x, h] = newton_picard(R, J, @(J, r) J\r, 0*c, 0, 1e-12); assert(norm(R(x)) < 1e-11 && length(h) < 7);
[y, h2] = newton_picard(R, J, @(J, r) J\r, 0*c, 99, 1e-12); assert(norm(x-y) < 1e-10 && length(h2) > length(h));
disp('ok')
