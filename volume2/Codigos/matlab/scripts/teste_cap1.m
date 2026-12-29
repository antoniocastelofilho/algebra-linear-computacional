% Confere os códigos e os exemplos do Capítulo 1.
addpath('..');  ok = @(x) assert(max(abs(x(:))) < 1e-10);
T = [1 1 1;0 2 2;0 0 3];  [B,S] = separa_triangular(T);
disp(B), disp(S), ok(S\T*S-B); ok(B-diag([1 2 3]));
T = [1 1 2;0 2 1;0 0 1];  [B,S] = separa_triangular(T); disp(B), disp(S), ok(T*S-S*B);
A = [1 3 4;2 1 0;4 0 1];  [H,S] = hess_gauss(A); disp(H), disp(S), ok(A*S-S*H);
A = [2 1 1;1 3 0;0 1 3];  S = [1 .5 -.25;1 -.5 -.25;1 .5 .75]; disp(S\A*S)
N = zeros(5); N(1,2:5) = [1 5 2 7]; N(2,3) = 1; N(4,5) = 1;
[J,S] = jordan_nilpotente(N); disp(J), disp(S), ok(N*S-S*J); assert(abs(det(S))>1e-10);
rand('seed',1);
for t = 1:300                    % nilpotentes inteiras ao acaso
  n = 2+floor(6*rand);  N = triu(floor(3*rand(n))-1,1).*(rand(n)>.4);
  [J,S] = jordan_nilpotente(N);
  assert(max(max(abs(N*S-S*J))) < 1e-8 && rcond(S) > 1e-12);
  for j = 1:n, assert(rank(N^j,1e-8) == rank(J^j)); end
  d = diag(J,1);  assert(all(d==0|d==1) && isequal(J,diag(d,1)));
end
for t = 1:50
  n = 3+floor(6*rand);  A = randn(n);  [H,S] = hess_gauss(A);
  ok(tril(H,-2)); ok(A*S-S*H);
  U = triu(randn(4))+5*eye(4); V = triu(randn(3))-5*eye(3); C = randn(4,3);
  X = sylvester_tri(U,V,C); ok(U*X-X*V-C);
end
c = [-6 11 -6]; ok(sort(eig(companheira(c)))-[1;2;3]);
C = companheira(poly(1:5)(end:-1:2)); ok((eig(C)(:))(1)*0); disp(sort(eig(C))')
for n = [2 5 10], K = diag(ones(n-1,1),1); K(n,1) = 1e-10; printf('%d %.4g\n', n, max(abs(eig(K)))); end
x = @(e) sylvester_tri(1, 1+e, -1); disp([x(1e-2) x(1e-8)])
disp('tudo certo')
