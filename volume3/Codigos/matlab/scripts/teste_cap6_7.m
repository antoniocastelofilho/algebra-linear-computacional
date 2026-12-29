% Testa os códigos dos capítulos 6 e 7.
addpath('..');
assert(isequal(full(2*interpola(3,1))', [1 2 1 0 0 0 0; 0 0 1 2 1 0 0; 0 0 0 0 1 2 1]));
n = 15; A = poisson3d(n); b = rand(n^3,1) - .5; P = @(z) A*z;
geo = @(B) interpola((round(size(B,1)^(1/3)) - 1)/2, 3);
H = hierarquia(A, geo, 30); x = 0*b; k = 0;
while norm(b - A*x) > 1e-6*norm(b), x = ciclo(H, b, x, 1, 1, 6/7); k = k+1; end
disp(k); assert(k <= 18);
[x,k] = gradprec(P, @(r) ciclo(H, r, 0*r, 1, 1, 6/7), b, 0*b, 1e-6, 50); disp(k); assert(k <= 10);
n = 10; A = poisson3d(n); b = rand(n^3,1) - .5; P = @(z) A*z;
for f = {@interp_rs, @interp_sa}
  H = hierarquia(A, f{1}, 50);
  [x,k] = gradprec(P, @(r) ciclo(H, r, 0*r, 1, 1, 2/3), b, 0*b, 1e-6, 50);
  disp(k); assert(k <= 12); assert(norm(b - A*x) <= 1e-5*norm(b));
end
T = spdiags(ones(9,1)*[-1 2 -1], -1:1, 9, 9); Q = 3*full(interp_sa(T)); assert(norm(Q(:,2)' - [0 1 2 3 2 1 0 0 0]) < 1e-12);
n = 7; A = poisson3d(n); b = rand(343,1); g3 = @(B) interpola((round(size(B,1)^(1/3))-1)/2, 3);
H = hierarquia(A, g3, 30); assert(norm(b - A*completo(H, b, 40, 1, 6/7)) < 1e-6);
H = hierarquia(2*speye(50), @interp_rs, 10); assert(size(H,1) == 1);
disp('ok')
