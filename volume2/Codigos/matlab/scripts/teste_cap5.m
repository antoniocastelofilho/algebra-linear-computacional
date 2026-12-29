% Testes dos códigos do Capítulo 5.
addpath('..'); rand('seed',2); randn('seed',2); mo=[0 0 0]; tp=0; tn=0;
for r=1:150
  n=1+floor(14*rand); A=randn(n); A=A+A'; if r>110, A=round(A); end
  if r>140, A=eye(n)+ones(n); end
  s=1e-12*(1+norm(A)); e=sort(eig(A));
  [a,b,Q]=tridiag_hous(A); T=diag(a); if n>1, T=T+diag(b,1)+diag(b,-1); end
  assert(norm(Q'*A*Q-T)<s);
  [d,X,p]=qr_tridiag(a,b,Q); tp=tp+p; tn=tn+n; assert(norm(A*X-X*diag(d))<s && norm(X'*X-eye(n))<1e-12 && norm(sort(d)-e)<s);
  [d,X]=jacobi_sim(A+(2*norm(A)+1)*eye(n),1e-15); d=d-2*norm(A)-1; assert(norm(A*X-X*diag(d))<s && norm(sort(d)-e)<s);
  [d,X]=dividir_conquistar(a,b); mo=max(mo,[norm(T*X-X*diag(d)) norm(X'*X-eye(n)) norm(sort(d)-e)]); 
  assert(norm(T*X-X*diag(d))<s && norm(X'*X-eye(n))<1e-12 && norm(sort(d)-e)<s);
  k=1+floor(n*rand); assert(abs(bissecao_tri(a,b,k,0)-e(k))<s);
end
disp(mo), printf('passos QR por autovalor: %.2f\n',tp/tn);
% matriz de Wilkinson W21+: pares de autovalores quase iguais
a=abs(-10:10)'; b=ones(20,1); T=diag(a)+diag(b,1)+diag(b,-1);
[d,X]=dividir_conquistar(a,b); printf('W21+: residuo %.1e ortog %.1e, dif dos 2 maiores %.2e\n',norm(T*X-X*diag(d)),norm(X'*X-eye(21)),diff(sort(d)(20:21)));
n=200; a=2*ones(n,1); b=-ones(n-1,1); T=diag(a)+diag(b,1)+diag(b,-1); ex=4*sin((1:n)'*pi/(2*(n+1))).^2;
[d,X]=dividir_conquistar(a,b); printf('n=200 DC: %.1e %.1e %.1e\n',norm(sort(d)-ex,inf),norm(T*X-X*diag(d)),norm(X'*X-eye(n)));
[d,X,p]=qr_tridiag(a,b,eye(n)); printf('n=200 QR: %.1e %.1e %.1e passos %d\n',norm(sort(d)-ex,inf),norm(T*X-X*diag(d)),norm(X'*X-eye(n)),p);
disp('tudo certo');
