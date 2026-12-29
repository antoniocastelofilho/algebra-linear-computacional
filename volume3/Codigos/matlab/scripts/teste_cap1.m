% Testes dos códigos do capítulo 1.
addpath('..'); rand('seed',1); randn('seed',1);
A = poisson3d(5); n = 125; x = randn(n,1);
[p,c,v] = monta_csr(A);
assert(norm(prod_csr(p,c,v,x)-A*x) < 1e-12)
assert(norm(prod_poisson3d(x,5)-A*x) < 1e-12)
R = sprand(7,4,0.3); R(3,:) = 0; [p,c,v] = monta_csr(R);
assert(norm(prod_csr(p,c,v,(1:4)')-R*(1:4)') < 1e-12)
% matriz com uma só linha/coluna
[p,c,v] = monta_csr(sparse([0 2 0 3])); assert(prod_csr(p,c,v,ones(4,1))==5)
% autovalores
n1=5; h=1/(n1+1); l=4*sin((1:n1)*pi*h/2).^2;
L=l'+l; L=L(:)+l; assert(norm(sort(L(:))-sort(eig(full(A))))<1e-12)
assert(abs(cond(full(A))-cot(pi*h/2)^2)<1e-10)
% fórmula da correção e as três otimalidades
b = randn(n,1); xs = A\b; x0 = randn(n,1); r0 = b-A*x0;
W = randn(n,4);
[x1,r1] = corrige(A,x0,r0,W,W); assert(norm(r1-(b-A*x1))<1e-11 && norm(W'*r1)<1e-10)
C = full(I=eye(n)) - A*W*((W'*A*W)\W'); assert(norm(C*r0-r1)<1e-10 && norm(C*C-C)<1e-10)
na = @(z) sqrt(z'*A*z); e0=xs-x0; e1=xs-x1;
q = W'*r0; assert(abs(na(e1)^2-(na(e0)^2-q'*((W'*A*W)\q)))<1e-9)
for t=1:50, assert(na(xs-x1-W*randn(4,1)*1e-2) >= na(e1)), end
B = randn(30); xs=randn(30,1); b=B*xs; x0=zeros(30,1); W=randn(30,3);
[x1,r1]=corrige(B,x0,b,W,B*W); assert(abs(norm(r1)-norm(b-B*W*((B*W)\b)))<1e-10)
Z=randn(30,3); W=B'*Z; [x1,r1]=corrige(B,x0,b,W,Z); assert(abs(norm(xs-x1)-norm(xs-W*(W\xs)))<1e-9)
% matriz triangular: uma varredura resolve
L = tril(randn(8))+5*eye(8); b=randn(8,1); [x,r]=relaxa(L,zeros(8,1),b,1:8); assert(norm(x-L\b)<1e-12)
% uma varredura = x + (D+L)\r
A2=full(A); b=randn(n,1); x0=randn(n,1); r=b-A2*x0;
[x,r1]=relaxa(A2,x0,r,1:n); assert(norm(x-(x0+tril(A2)\r))<1e-12)
% cota do teorema (escolha de Southwell)
mu=min(eig(A2))/6; xs=A2\b; x=zeros(n,1); r=b; E=na(xs);
for k=1:500, [x,r]=relaxa_maior(A2,x,r,0,1); assert(na(xs-x)^2 <= (1-mu/n)^k*E^2*(1+1e-10)); end
% exemplo 3x3 à mão
T=[2 -1 0;-1 2 -1;0 -1 2]; x=zeros(3,1); r=[1;0;1];
for i=1:3, [x,r]=relaxa(T,x,r,i); disp([x' r' (ones(3,1)-x)'*r]), end
disp('ok')
