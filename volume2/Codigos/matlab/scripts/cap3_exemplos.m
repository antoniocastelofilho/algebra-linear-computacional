% Exemplos numéricos do Capítulo 3.
addpath('..'); warning('off','all');
A=[4 1 0;1 3 1;0 1 2]; l=3+sqrt(3); q=null(A-l*eye(3)); 
x=[1;1;1]/sqrt(3); disp('potencia: k erro_lambda sen(theta)')
for k=0:20, m=x'*A*x; if any(k==[0 1 2 3 5 10 15 20]), printf('%d %.3e %.3e %.3e\n',k,abs(m-l),norm(x-q*(q'*x)),norm(A*x-m*x)); end, y=A*x; x=y/norm(y); end
disp('razoes'), disp([3/l (3/l)^2])
[la,x,k]=potencia(A,[1;1;1],1e-10,1000); disp([la k])
[la,x,k]=iter_inversa(A,4.7,[1;1;1],1e-12,100); disp([la k])
B=A-1.5*eye(3); % deslocada
[la,x,k]=potencia(A-2.1*eye(3),[1;1;1],1e-10,1000); disp([la+2.1 k])
disp('inversa tau=4.7'); x=[1;1;1]/sqrt(3); for k=1:6, z=(A-4.7*eye(3))\x; x=z/norm(z); printf('%d %.3e\n',k,norm(x-q*(q'*x))); end
disp('RQI'); x=[1;1;1]/sqrt(3); for k=0:4, m=x'*A*x; printf('%d %.16f %.2e %.2e\n',k,m,abs(m-l),norm(x-q*(q'*x))); z=(A-m*eye(3))\x; x=z/norm(z); end
% nao normal RQI
C=[4 5 0;0 3 1;1 1 2]; e=eig(C); disp(e.')
x=[1;1;1]/sqrt(3); for k=0:6, m=x'*C*x; printf('%d %.3e\n',k,min(abs(m-e))); z=(C-m*eye(3))\x; x=z/norm(z); end
% deflacao
[la,x]=potencia(A,[1;1;1],1e-14,1000); [B,w,v]=deflacao_hous(A,x); disp(B), disp(eig(B)')
A=[2 1 1;1 3 0;0 1 3]; [B,w,v]=deflacao_hous(A,[1;1;1]); disp(B), disp(w'), disp(eig(B)')
% subespacos
A=diag([10 9 3 2 1])+triu(ones(5),1); [Q,R]=qr(ones(5,2)+[eye(2);zeros(3,2)],0);
for k=[1 5 10 20], [Q2,T]=iter_subespacos(A,Q,k); r=norm(A*Q2-Q2*T); printf('%d %.3e  ',k,r); disp(sort(eig(T))'); end
[Q,T]=iter_subespacos([4 1 0;1 3 1;0 1 2],eye(3),10); disp(T)
[Q,T]=iter_subespacos([4 1 0;1 3 1;0 1 2],eye(3),30); disp(T)
% Markov/primitivas
P=[0 0 1;1 0 0;0 1 0]; disp(abs(eig(P))')
