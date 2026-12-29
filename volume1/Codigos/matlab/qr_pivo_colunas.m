function [Q, R, p] = qr_pivo_colunas(A)
% A(:,p) = Q*R por Householder com pivoteamento de
% colunas: a cada passo, a coluna de maior norma vai
% para a posição k.
  [m, n] = size(A);  Q = eye(m);  R = A;  p = 1:n;
  for k = 1:min(m, n)
    [~, j] = max(sum(R(k:m,k:n).^2, 1));  j = j + k - 1;
    R(:,[k j]) = R(:,[j k]);  p([k j]) = p([j k]);   % T_{k,j}
    x = R(k:m,k);
    s = -sign(x(1));  if s == 0, s = -1; end
    v = x;  v(1) = x(1) - s*norm(x);
    if k < m && norm(v) > 0           % na linha m, só a troca
      R(k:m,:) = R(k:m,:) - (2/(v'*v)) * v * (v'*R(k:m,:));
      Q(:,k:m) = Q(:,k:m) - (2/(v'*v)) * (Q(:,k:m)*v) * v';
    end
  end
end
