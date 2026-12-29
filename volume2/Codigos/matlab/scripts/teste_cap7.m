% Testes de Schur complexa e do reinício de Lanczos.
addpath('..'); randn('seed',1);
for r=1:50, A=randn(8); [T,Q]=schur_francis(A); [T,Q]=schur_complexa(T,Q); X=Q*autovetores_tri(T);
 assert(norm(A*X-X*diag(diag(T)))<1e-8); end
[l,X]=lanczos_reinicio(@(x)x,ones(9,1),1,6,1e-10); assert(abs(l-1)<1e-12);
d=[1 1 1 2 2 3 3 3 4 4]'; [l,X]=lanczos_reinicio(@(x)d.*x,ones(10,1),2,6,1e-10); assert(norm(l-[4;3])<1e-12);
disp('ok');
