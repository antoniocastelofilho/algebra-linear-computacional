function [H, S] = hess_gauss(A)
% H = inv(S)*A*S Hessenberg superior, por matrizes
% de Gauss com pivoteamento.
  n = size(A,1);  S = eye(n);
  for k = 1:n-2
    [m, p] = max(abs(A(k+1:n,k)));  p = p + k;
    if m > 0
      % troca as linhas e as colunas k+1 e p
      A([k+1 p],:) = A([p k+1],:);
      A(:,[k+1 p]) = A(:,[p k+1]);
      S(:,[k+1 p]) = S(:,[p k+1]);
      l = A(k+2:n,k) / A(k+1,k);
      A(k+2:n,k:n) = A(k+2:n,k:n) - l * A(k+1,k:n);
      % a etapa das colunas não altera a coluna k
      A(:,k+1) = A(:,k+1) + A(:,k+2:n) * l;
      S(:,k+1) = S(:,k+1) + S(:,k+2:n) * l;
      A(k+2:n,k) = 0;
    end
  end
  H = A;
end
