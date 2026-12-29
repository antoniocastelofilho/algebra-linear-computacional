% Exemplos numéricos do Capítulo 4.
addpath('..');
H=[4 1 2 0;1 3 1 1;0 1 2 1;0 0 1 1]; disp(eig(H).')
disp('subdiagonal h43 por tipo')
for t=0:2, G=H; printf('tipo %d:',t); for k=1:6, G=qr_translacao(G,t); printf(' %.1e',abs(G(4,3))); end, printf('  h44=%.12f\n',real(G(4,4))); end
disp('n nao simetrica'); H=[1 2 3 4;5 6 7 8;0 9 1 2;0 0 3 4]; disp(eig(H).')
for t=0:2, G=H; printf('tipo %d:',t); for k=1:7, G=qr_translacao(G,t); printf(' %.1e',abs(G(4,3))); end, printf('\n'); end
% cota quadratica
H=[4 1 2;1 3 1;0 1e-2 1]; G=qr_translacao(H,1); B=H(1:2,1:2)-eye(2); printf('%.3e <= %.3e\n',abs(G(3,2)),1e-4*norm(H(1:2,3))/min(svd(B))^2);
H=[4 1 0;1 3 1e-2;0 1e-2 1]; G=qr_translacao(H,1); printf('sim %.3e <= %.3e\n',abs(G(3,2)),1e-6/min(svd(H(1:2,1:2)-eye(2)))^2);
% raizes de (t-1)...(t-n) pela companheira
for n=[5 10 15 20]
 p=poly(1:n); C=companheira(p(end:-1:2)(:)); B=balanceia(C);
 T=schur_francis(C); Tb=schur_francis(B); x=(1:n)';
 [~,i]=sort(real(eig(T))); e=eig(T)(i); [~,i]=sort(real(eig(Tb))); eb=eig(Tb)(i);
 printf('n=%d erro sem %.1e com %.1e normas %.1e %.1e\n',n,max(abs(e-x)),max(abs(eb-x)),norm(C),norm(B));
 if n==20, disp(eb.'); r=zeros(20,1); for j=1:20, q=abs(p)*(j.^(20:-1:0))'; r(j)=q/abs(polyval(polyder(p),j))/j; end, disp(r'), end
end
