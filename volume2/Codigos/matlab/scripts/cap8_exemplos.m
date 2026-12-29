% Testes e exemplos numéricos do Capítulo 8.
addpath('..'); rand('seed',5); randn('seed',5); m=0;
for r=1:100, A=randn(5)*10*rand; E=expm(A); m=max(m,norm(expm_pade(A)-E)/norm(E)); end, printf('expm: %.1e\n',m);
disp(expm_pade([0 1;-1 0])), disp([cos(1) sin(1)])
% serie direta x escala: exp(-20)
A=[-49 24;-64 31]; E=expm_pade(A); disp(E), S=eye(2);X=eye(2);for k=1:200,X=X*A/k;S=S+X;end, disp(S)
% transitorio
A=[-1 100;0 -2]; for t=[0 .1 .3 .7 1 2 5 10], printf('%g: %.3g  ',t,norm(expm_pade(t*A))); end, disp('')
% edificio de 5 andares
n=5; m=1; k=1; K=full(spdiags([-ones(n,1) 2*ones(n,1) -ones(n,1)],-1:1,n,n)); K(n,n)=1; M=eye(n);
[l,X]=simetrico_gen(K,M); disp(sqrt(l)'), disp(2*sin((2*(1:5)-1)*pi/(2*(2*n+1)))), disp(X)
% quadratico com amortecimento
C=0.1*K; Z=zeros(n); I=eye(n); [S,T]=qz_simples([Z I;-K -C],[I Z;Z M]); disp((diag(S)./diag(T)).')
w2=l; disp([-0.05*w2+1i*sqrt(w2-(0.05*w2).^2)].')
% membrana quadrada
for N=[10 20 40 80], h=1/N; M=false(N+1); M(2:N,2:N)=true; A=laplaciano_regiao(M,h); [lam,X]=inverte_desloca(A,speye(size(A)),0,4,20); printf('N=%d %.4f %.4f %.4f %.4f erro1 %.4f\n',N,lam,abs(lam(1)-2*pi^2)); end, disp(pi^2*[2 5 5 8])
% membrana em L (três quadrados unitários)
for N=[10 20 40 80], h=1/N; M=false(2*N+1); M(2:2*N,2:2*N)=true; M(N+1:end,N+1:end)=false; A=laplaciano_regiao(M,h); [lam,X]=inverte_desloca(A,speye(size(A)),0,4,20); printf('L N=%d n=%d %.5f %.5f %.5f %.5f\n',N,size(A,1),lam); end
% pagerank
L=[0 0 1 1 0;1 0 0 0 0;1 1 0 1 0;0 0 0 0 0;0 0 0 1 0]; [x,k]=pagerank_potencia(sparse(L),.85,1e-10); disp(x'), disp(k)
n=20000; r=ceil(n*rand(8*n,1).^2); L=sparse(r,ceil(n*rand(8*n,1)),1,n,n)>0; L=double(L); for al=[.5 .85 .95 .99], tic; [x,k]=pagerank_potencia(L,al,1e-8); printf('alfa %.2f k=%d t=%.2f\n',al,k,toc); end
% clube de caratê
A=load('karate.txt'); W=full(sparse(A(:,1),A(:,2),1,34,34)); W=W+W'; [v,lam]=fiedler(W); if v(1)>0, v=-v; end, printf('lambda2=%.4f\n',lam); a=find(v<0)'; disp(a), hi=[1:9 11:14 17 18 20 22]; disp(setxor(a,hi)), disp(v(setxor(a,hi))'), sg=v<0; printf('corte %d\n',sg'*W*(1-sg));
disp(sort(abs(v))'(1:5))
g=zeros(34,1); g(hi)=1; printf('corte real %d\n',g'*W*(1-g));
