% Testes dos códigos do Capítulo 4.
addpath('..'); rand('seed',1); randn('seed',1); tot=0; nn=0;
for r=1:200
  n=2+floor(11*rand); A=randn(n); if r>150, A=round(A); end
  [H,Q]=hess_hous(A); assert(norm(Q'*A*Q-H)<1e-12*(1+norm(A)) && norm(tril(H,-2))==0);
  [T,Q,p]=schur_francis(A); tot=tot+p; nn=nn+n;
  assert(norm(Q'*Q-eye(n))<1e-12); assert(norm(A*Q-Q*T)<1e-12*(1+norm(A)));
  assert(norm(tril(T,-2))==0); d=diag(T,-1); assert(~any(d(1:end-1)&d(2:end)));
  for k=find(d)', assert((T(k,k)-T(k+1,k+1))^2/4+T(k,k+1)*d(k)<0); end
  S=triu(randn(n)); X=autovetores_tri(S); assert(norm(S*X-X*diag(diag(S)))<1e-10*norm(S));
  if n>1, [T2,Q2]=troca_schur(S,eye(n),1); assert(norm(Q2'*S*Q2-T2)<1e-12*norm(S) && abs(T2(1,1)-S(2,2))<1e-12*norm(S)); end
  [B,d]=balanceia(A); assert(norm(diag(d)*B-A*diag(d))==0);
end
A=[0 0 1;1 0 0;0 1 0]; [T,Q,p]=schur_francis(A); assert(norm(A*Q-Q*T)<1e-13); printf('ciclica: %d passos\n',p);
A=randn(100); [T,Q,p]=schur_francis(A); printf('n=100: %d passos, residuo %.1e, ortog %.1e\n',p,norm(A*Q-Q*T)/norm(A),norm(Q'*Q-eye(100)));
printf('passos por autovalor %.2f\n',tot/nn); disp('tudo certo');
