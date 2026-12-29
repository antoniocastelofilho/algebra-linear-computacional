function [A, B, Q, Z, passos] = qz_simples(A, B)
% Decomposição de Schur generalizada (complexa):
% Q'*A*Z e Q'*B*Z triangulares superiores.
  [A, B, Q, Z] = hess_tri(A, B);  q = size(A,1);
  nA = norm(A,1);  nB = norm(B,1);  passos = 0;  it = 0;
  while q > 1
    p = q;
    while p > 1
      if abs(A(p,p-1)) <= eps*nA, A(p,p-1) = 0; break; end
      p = p - 1;
    end
    if p == q, q = q - 1;  it = 0;  continue; end
    it = it + 1;  passos = passos + 1;
    if it > 60, error('sem convergência'); end
    for k = p:q
      if abs(B(k,k)) <= eps*nB, B(k,k) = 0; end
    end
    x = A(p,p);  y = A(p+1,p);
    if B(p,p) ~= 0 && B(q,q) ~= 0 && B(q-1,q-1) ~= 0
      i = [q-1 q];  M = A(i,i) / B(i,i);  e = eig(M);
      if mod(it,10) == 0, e = e + abs(M(2,1)); end
      [~, j] = min(abs(e - M(2,2)));  x = x - e(j)*B(p,p);
    end
    for k = p:q-1
      l = [k k+1];  G = rot_c(x, y);    % linhas k e k+1
      A(l,:) = G*A(l,:);  B(l,:) = G*B(l,:);
      Q(:,l) = Q(:,l)*G';
      if k > p, A(k+1,k-1) = 0; end
      H = rot_c(B(k+1,k+1), -B(k+1,k))';
      A(:,l) = A(:,l)*H;  B(:,l) = B(:,l)*H;
      Z(:,l) = Z(:,l)*H;  B(k+1,k) = 0;
      if k < q-1, x = A(k+1,k);  y = A(k+2,k); end
    end
  end
end
