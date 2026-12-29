% Testes e exemplos numéricos do Capítulo 7.
addpath('..'); rand('seed',4); randn('seed',4);
n=30; A=randn(n); [Q,H]=arnoldi(@(x)A*x,ones(n,1),12); assert(norm(A*Q(:,1:12)-Q*H)<1e-12);
% laplaciano 2D, malha 50 x 50
N=50; e=ones(N,1); T=spdiags([-e 2*e -e],-1:1,N,N); I=speye(N); A=kron(I,T)+kron(T,I); n=N^2;
s=4*sin((1:N)'*pi/(2*(N+1))).^2; ex=sort(reshape(s+s',[],1),'descend'); l1=ex(1);
b=randn(n,1); [a,bb,Q]=lanczos(@(x)A*x,b,120,true);
disp('k  Lanczos  potencia')
x=b/norm(b); kp=0; for k=[10 20 40 60 80 120]
 th=max(eig(diag(a(1:k))+diag(bb(1:k-1),1)+diag(bb(1:k-1),-1)));
 while kp<k-1, x=A*x; x=x/norm(x); kp=kp+1; end
 printf('%d %.1e %.1e\n',k,l1-th,l1-x'*A*x); end
disp(ex(1:4)')
% perda de ortogonalidade
d=[linspace(0,1,199)';2]; D=spdiags(d,0,200,200); 
for r=[true false], [a,bb,Q]=lanczos(@(x)D*x,ones(200,1),60,r); 
 for k=[10 20 30 40 60], K=diag(a(1:k))+diag(bb(1:k-1),1)+diag(bb(1:k-1),-1); t=sort(eig(K),'descend');
 printf('reort %d k=%d ortog %.1e ritz %.12f %.12f %.12f\n',r,k,norm(Q(:,1:k)'*Q(:,1:k)-eye(k)),t(1:3)); end, end
% reinicio
[lam,X,np]=lanczos_reinicio(@(x)A*x,b,4,20,1e-10); disp(lam'), printf('produtos %d residuo %.1e\n',np,norm(A*X-X*diag(lam)));
[lam,X,np]=inverte_desloca(A,speye(n),0,6,20); printf('%.12f ',lam); printf('\nprod %d erro %.1e residuo %.1e\n',np,norm(lam-ex(end:-1:end-5),inf),norm(A*X-X*diag(lam)));
[lam,X,np]=inverte_desloca(A,speye(n),3.5,6,20); [~,i]=sort(abs(ex-3.5)); printf('tau=3.5 prod %d erro %.1e\n',np,norm(sort(lam)-sort(ex(i(1:6)))));
[lam,X,np]=lanczos_reinicio(@(x)A*x-8*x,b,4,20,1e-10); printf('menores sem inverter: prod %d erro %.1e\n',np,norm(lam+8-ex(end:-1:end-3)));
B=spdiags(1+rand(n,1),0,n,n); [lam,X]=inverte_desloca(A,B,0,4,20); printf('gen %.1e\n',norm(A*X-B*X*diag(lam)));
% SVD esparsa
S=sprand(2000,800,.005); [d,f,U,V]=bidiag_lanczos(S,ones(800,1),40); s=svd(diag(d)+diag(f(1:39),1)); z=svd(full(S)); printf('svd %.6f %.6f | %.6f %.6f | %.6f %.6f\n',[s(1:3) z(1:3)]'); printf('rel %.1e\n', norm(S*V(:,1:40)-U*(diag(d)+diag(f(1:39),1))));
% Ritz nao normal
