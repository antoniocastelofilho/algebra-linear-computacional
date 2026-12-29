function [L, D, p] = ldlt_bk(A)
% A(p,p) = L*D*L', com A simétrica e D diagonal por blocos
% 1x1 e 2x2. Pivoteamento de Bunch-Kaufman.
  n = size(A,1);  p = 1:n;  L = eye(n);  D = zeros(n);
  alfa = (1 + sqrt(17)) / 8;  k = 1;
  while k <= n
    s = 1;  r = k;                     % 1x1, sem troca
    if k < n
      [eta, i] = max(abs(A(k+1:n,k)));  i = i + k;
      if abs(A(k,k)) < alfa * eta
        omega = max(abs(A([k:i-1, i+1:n], i)));
        if abs(A(k,k)) * omega < alfa * eta^2
          r = i;                       % 1x1, com troca, ou
          if abs(A(i,i)) < alfa * omega, s = 2; end    % 2x2
        end
      end
    end
    j = k + s - 1;  K = k:j;  I = j+1:n;
    A([j r],:) = A([r j],:);                  % T_{j,r} * A
    A(:,[j r]) = A(:,[r j]);                  % A * T_{j,r}
    L([j r],1:k-1) = L([r j],1:k-1);  p([j r]) = p([r j]);
    D(K,K) = A(K,K);
    if any(any(D(K,K)))
      L(I,K) = A(I,K) / D(K,K);               % C * E^{-1}
      S = A(I,I) - L(I,K) * A(I,K)';          % B - C*E^{-1}*C'
      A(I,I) = tril(S) + tril(S,-1)';         % simetria exata
    end
    k = k + s;
  end
end
