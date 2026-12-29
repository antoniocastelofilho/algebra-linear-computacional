% Testes dos códigos do Capítulo 6.
addpath('..'); rand('seed',3); randn('seed',3); tp=0; tn=0; tq=0;
for r=1:150
  n=1+floor(10*rand); m=n+floor(5*rand); A=randn(m,n); 
  if r>120, A=randn(m,max(1,n-2))*randn(max(1,n-2),n); end, if r>145, A=triu(ones(n),1); m=n; end
  [d,f,U,V]=bidiag_hous(A); B=diag(d); if n>1, B=B+diag(f,1); end
  e=1e-13*(1+norm(A)); assert(norm(U'*A*V-[B;zeros(m-n,n)])<10*e);
  [U,s,V,p]=svd_golub_kahan(A); tp=tp+p; tn=tn+n;
  assert(norm(U(:,1:n)*diag(s)*V'-A)<10*e && norm(U'*U-eye(m))<1e-12 && norm(V'*V-eye(n))<1e-12 && norm(s-svd(A))<10*e);
  if r<=120, [U,s,V]=svd_jacobi(A,1e-15); assert(norm(U*diag(s)*V'-A)<10*e && norm(U'*U-eye(n))<1e-11 && norm(s-svd(A))<10*e); end
  A=randn(n); A=A+A'; M=randn(n); B=M*M'+0.1*eye(n); [l,X]=simetrico_gen(A,B);
  assert(norm(A*X-B*X*diag(l))<1e-9*(1+norm(A))*cond(B)^.5 && norm(X'*B*X-eye(n))<1e-9);
  A=randn(n); B=randn(n); if r>100 && n>2, B(:,1)=B(:,2); end, if r>130, B(1:2:end,:)=0; end
  [S,T,Q,Z,p]=qz_simples(A,B); tq=tq+p;
  assert(norm(Q'*A*Z-S)<1e-11 && norm(Q'*B*Z-T)<1e-11 && norm(tril(S,-1))<1e-12 && norm(tril(T,-1))==0);
end
printf('passos por valor singular %.2f; passos QZ por autovalor %.2f\n',tp/tn,tq/tn); disp('tudo certo');
