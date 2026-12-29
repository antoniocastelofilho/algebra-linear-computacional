% Números do capítulo 1.
addpath('..');
p2 = @(n) kron(speye(n),spdiags(ones(n,1)*[-1 2 -1],-1:1,n,n))+kron(spdiags(ones(n,1)*[-1 2 -1],-1:1,n,n),speye(n));
printf('Preenchimento: dim n N nnz(A) nnz(G) flops s(s+1)/2\n')
for q = {[3 10],[3 20],[3 30],[3 40],[2 32],[2 89],[2 164],[2 253]}
  d=q{1}(1); n=q{1}(2);
  if d==3, A=poisson3d(n); else A=p2(n); end
  c = symbfact(A(p=symamd(A),p)); s=n^(d-1);
  printf('%d %4d %7d %8d %10d %.3e %d\n',d,n,n^d,nnz(A),sum(c),sum(c.^2),s*(s+1)/2)
end
printf('Varreduras para reduzir o residuo de 1e-6: n k flops(2 nnz por varredura)\n')
for n=[10 20 40]
  A=poisson3d(n); N=n^3; b=ones(N,1); L=tril(A); x=zeros(N,1); r=b; k=0;
  while norm(r)>1e-6*norm(b), x=x+L\r; r=b-A*x; k++; end
  printf('%d %d %.3e\n',n,k,k*2*nnz(A))
end
printf('Criterio de parada\n')
g=@(t) t.*(1-t).*exp(t); g2=@(t) -t.*(3+t).*exp(t);
for n=[10 20 40]
  h=1/(n+1); t=(1:n)'*h; [X,Y,Z]=ndgrid(t,t,t); X=X(:);Y=Y(:);Z=Z(:);
  u=g(X).*g(Y).*g(Z); f=-(g2(X).*g(Y).*g(Z)+g(X).*g2(Y).*g(Z)+g(X).*g(Y).*g2(Z));
  A=poisson3d(n)/h^2; uh=pcg(A,f,1e-13,2000); nh=@(v) h^1.5*norm(v);
  printf('n=%d disc=%.2e tau=%.2e f=%.2e\n',n,nh(u-uh),nh(A*u-f),nh(f))
  if n==20
  x=0*f; r=f; L=tril(A); k=0;
  for tol=[1e-1 1e-2 1e-3 1e-4 1e-6 1e-8]
    while nh(r)>tol*nh(f), x=x+L\r; r=f-A*x; k++; end
    printf('%.0e %4d res=%.2e alg=%.2e total=%.2e\n',tol,k,nh(r),nh(uh-x),nh(u-x))
  end, end
end
