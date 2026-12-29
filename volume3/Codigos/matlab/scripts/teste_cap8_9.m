% Testa os códigos dos capítulos 8 e 9.
addpath('..');
A = [1 0; 0 1; 1 1]; b = [1; 0; 0]; P = @(x) A*x; Q = @(y) A'*y;
assert(norm(cgls(P, Q, b, 0, 1) - [.5; 0]) < 1e-14);
[x, h] = lsqr_gk(P, Q, b, 0, 2); assert(norm(x - [2; -1]/3) < 1e-14); assert(norm(h.^2 - [1 1/2 1/3]) < 1e-14);
A = randn(40,15); b = randn(40,1); P = @(x) A*x; Q = @(y) A'*y;
assert(norm(cgls(P, Q, b, 0, 6) - lsqr_gk(P, Q, b, 0, 6)) < 1e-10);
assert(norm(lsqr_gk(P, Q, b, 1e-13, 60) - A\b) < 1e-8);
[U,S,V] = svd(A, 'econ'); s = diag(S); w = 1/s(1)^2;
assert(norm(landweber(P, Q, b, w, 7) - V*((1 - (1 - w*s.^2).^7)./s.*(U'*b))) < 1e-10);
T = tomografia(20, [0 pi/4], 31); q = full(sum(T,2)); assert(isequal(size(T), [62 400]));
assert(max(abs(q(1:31) - 20)) < .6 && abs(q(47) - 20*sqrt(2)) < .6);
n = 6; A = poisson3d(n)*(n+1)^2; u = rand(n^3,1); z = u; d = 1 + .02*diag(A);
for k = 1:3, z = (speye(n^3) + .02*A)\z; end
assert(norm(calor(A, u, .02, 3, @(r) r./d, 1e-10) - z) < 1e-8);
n = 60; D = double(rand(n) < .05); D(:,1) = 0; D = D - diag(diag(D)); s = sum(D);
D = D./max(s,1); G = .85*(D + (s == 0)/n) + .15/n; x = ones(n,1)/n;
for k = 1:300, x = G*x; end
assert(norm(pagerank_gs(sparse(D), .85, 1e-13, 500) - x, 1) < 1e-11);
I4 = eye(4); e = I4(:,1); F = I4(:,1:2);
assert(norm(lsqr_gk(@(z) z, @(z) z, e, 1e-10, 9) - e) < 1e-14);
assert(~any(lsqr_gk(@(z) z, @(z) z, 0*e, 1e-10, 9)));
assert(~any(lsqr_gk(@(z) F*z, @(z) F'*z, I4(:,4), 1e-10, 9)));
assert(norm(kaczmarz(2*I4, 2*e, 0*e, 1:4, .2) - .2*e) < 1e-14);
[x,k] = pagerank_gs(sparse(D), .85, 1e-13, 3); assert(k == 3);
disp('ok');
