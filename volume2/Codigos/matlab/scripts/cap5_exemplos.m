% Exemplos numéricos do Capítulo 5.
addpath('..');
A=[4 1 2 0;1 3 1 2;2 1 2 1;0 2 1 1]; [a,b,Q]=tridiag_hous(A); disp(a'),disp(b')
% Jacobi: off por varredura
rand('seed',1); n=10; B=rand(n); B=B+B'; off=@(M) norm(M-diag(diag(M)),'fro');
M=B; printf('varredura 0 %.2e\n',off(M));
for v=1:6
 for p=1:n-1, for q=p+1:n, if M(p,q)~=0
  z=(M(q,q)-M(p,p))/(2*M(p,q)); t=1/(abs(z)+sqrt(1+z^2)); if z>=0,t=-t; end
  c=1/sqrt(1+t^2); s=c*t; G=[c s;-s c]; i=[p q]; M(i,:)=G*M(i,:); M(:,i)=M(:,i)*G'; end, end, end
 printf('varredura %d %.2e\n',v,off(M));
end
% matriz graduada (Demmel)
A=[1e40 1e29 1e19;1e29 1e20 1e9;1e19 1e9 1]; format long e
d=jacobi_sim(A,1e-15); disp(sort(d)')
[a,b,Q]=tridiag_hous(A); d=qr_tridiag(a,b,Q); disp(sort(d)')
C=[4 1 1;1 3 1;1 1 2]; D=diag([1e-8 1 1e-4]); A=D*C*D;
disp(sort(jacobi_sim(A,1e-15))'), [a,b,Q]=tridiag_hous(A);
disp(sort(qr_tridiag(a,b,Q))'), disp(sort(eig(A))')
format short
% QR tridiagonal: ultimas entradas
a=[4;3;2;1]; b=[1;1;1]; T=diag(a)+diag(b,1)+diag(b,-1); G=T; for k=1:4, G=qr_translacao(G,2); printf('%d %.3e\n',k,abs(G(4,3))); end
% contagem
for t=[1 2 3 4], printf('nu(%d)=%d ',t,conta_menores(a,b,t)); end, disp(eig(T)')
% secular
d=[1;2;3;4]; z=ones(4,1)/2; [l,V]=posto1_diag(d,z,1); disp(l')
