% Testa os códigos dos capítulos 4 e 5.
addpath('..');
rand('seed',4); n = 30; A = 4*eye(n) + (rand(n)-.5); b = rand(n,1); z0 = 0*b;
P = @(z) A*z;
V = b; for j = 1:4, V = [V A*V(:,end)]; end
[x,h] = gmres(P, b, z0, 5, 0); assert(norm(x - V*((A*V)\b)) < 1e-8);
assert(abs(h(end) - norm(b-A*x)) < 1e-10);
[x,k] = bicgstab(P, b, z0, 1e-10, 200); assert(norm(b-A*x) < 1e-8);
S = (A+A')/2 - 4*eye(n);
xg = gmres(@(z) S*z, b, z0, 7, 0); xm = minres(@(z) S*z, b, 0, 7);
assert(norm(xg-xm) < 1e-8);
G = cholinc([4 -1 -1 0; -1 4 0 -1; -1 0 4 -1; 0 -1 -1 4]);
assert(norm(diag(G).^2 - [4; 15/4; 15/4; 52/15]) < 1e-12);
K = full(poisson3d(5)); b = rand(125,1); z0 = 0*b; P = @(z) K*z;
G = cholinc(K); M = G*G'; assert(norm((M-K).*(K~=0)) < 1e-12);
[x,k] = gradprec(P, @(r) G'\(G\r), b, z0, 1e-10, 200); assert(norm(b-K*x) < 1e-8);
T = schwarz(K, {1:50, 26:100, 76:125});
[x,k] = gradprec(P, T, b, z0, 1e-10, 200); assert(norm(b-K*x) < 1e-8);
[x,h] = fgmres(P, @(q,k) gradconj(P, q, 0*q, .1, 50), b, 30, 1e-9);
assert(norm(b-K*x) < 1e-7);
[x,k] = bicgstab(@(z) 3*z, b, z0, 1e-10, 9); assert(k == 1 && norm(b-3*x) < 1e-12);
[x,h] = gmres_m(P, b, z0, 5, 1e-10, 999); assert(norm(b-K*x) < 1e-8);
[x,h] = fgmres(P, @(q,k) q, z0, 5, 1e-9); assert(~any(x));
A = 4*eye(6) + ones(6); B = [eye(3) ones(3)]; S = B*(A\B'); b = (1:9)';
K = [A B'; B zeros(3)]; M = blkdiag(A, S);
[x,k] = minres_prec(@(z) K*z, @(r) M\r, b, 1e-9, 50);
assert(k <= 3 && norm(b-K*x) < 1e-6); disp('ok')
