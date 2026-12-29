% Testa os códigos dos capítulos 2 e 3.
addpath('..');
n = 10; A = poisson3d(n); N = n^3; b = ones(N,1); h = 1/(n+1);
P = @(z) A*z; z0 = zeros(N,1);
[x,k1] = gradconj(P, b, z0, 1e-6, 1000);
[x,k2] = maxdescida(P, b, z0, 1e-6, 1000);
[x,k3] = chebyshev(P, @(r) r/6, b, cos(pi*h), 1e-6, 1000);
assert(isequal([k1 k2 k3], [20 302 50]));
B = full(poisson3d(3)); c = (1:27)'; w = 1.4; y = cos(c);
M = diag(diag(B))/w + tril(B,-1);
assert(norm(sor(B,c,y,w) - (y + M\(c-B*y))) < 1e-10);
x = [0;0]; for k = 1:60, x = kaczmarz([1 2;2 1],[3;3],x,1:2); end
assert(norm(x-1) < 1e-9); disp('ok')
