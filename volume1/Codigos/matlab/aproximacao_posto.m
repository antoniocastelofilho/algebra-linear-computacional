function Ak = aproximacao_posto(A, k)
% Melhor aproximação de posto k de A nas normas 2 e
% de Frobenius
% (SVD truncada): Ak = soma de sigma_j u_j v_j', j <= k.
  [U, S, V] = svd(A);
  Ak = U(:,1:k) * S(1:k,1:k) * V(:,1:k)';
end
