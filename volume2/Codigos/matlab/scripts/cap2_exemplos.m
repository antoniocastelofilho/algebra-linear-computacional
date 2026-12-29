% Exemplos numéricos do Capítulo 2.
addpath('..'); format short g
A=[1 .01 .01;.01 2 .01;.01 .01 3]; a=.02; D=diag([a 1 1]);
[c,r]=gershgorin(A); disp([c r]), [c,r]=gershgorin(D*A/D); disp([c r]), printf('%.8f ',eig(A)); disp('')
W=diag(20:-1:1)+20*diag(ones(19,1),1);
[l,k]=cond_autovalores(W); [l,i]=sort(real(l)); disp([l k(i)](1:20,:))
W1=W; W1(20,1)=1e-10; e=eig(W1); disp(sortrows([real(e) imag(e)]))
B=[.9 100;0 .8]; for k=[1 2 5 9 10 20 50 100 200], printf('%d %.4g\n',k,norm(B^k)); end
[l,k]=cond_autovalores([1 1;0 1.001]); disp([l k])
% normal x nao normal, sep
for d=[1 .1 .01], T=[1 10;0 1+d]; [l,k]=cond_autovalores(T); printf('%g %g\n',d,k(1)); end
% residuo e Rayleigh
A=[4 1 0;1 3 1;0 1 2]; x=[1;.8;.4]; x/=norm(x); m=x'*A*x; r=A*x-m*x; printf('%.8f %.4g %.8f\n',m,norm(r),max(eig(A))); printf('%.6f ',eig(A)); disp('')
A11=[1 1;0 1.1]; n=10; T=diag(1:n)*.0+eye(n)*0; B=eye(n)*2-triu(ones(n),1); printf('smin(B-I)=%g dist 1\n',min(svd(B-eye(n))));
