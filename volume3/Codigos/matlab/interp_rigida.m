function [P, R] = interp_rigida(A, V, m, teta)
% Agregação suavizada que reproduz as colunas de V, com m incógnitas por
% ponto. R tem os vetores do nível seguinte.
  if nargin < 4, teta = 0.05; end
  [n, q] = size(V); [i, j, v] = find(A);
  N = sqrt(sparse(ceil(i/m), ceil(j/m), v.^2, n/m, n/m));   % norma de cada bloco
  D = spdiags(1./sqrt(full(diag(N))), 0, n/m, n/m); N = D*N*D;
  ag = agrega(N > teta & ~speye(n/m)); na = max(ag); R = zeros(q*na, q);
  I = cell(na,1); J = I; W = I; linhas = reshape(1:n, m, []);
  for k = 1:na
    l = reshape(linhas(:, ag == k), [], 1); [Q, Rk] = qr(V(l,:), 0);
    R(q*(k-1)+(1:q), :) = Rk; W{k} = Q(:);
    I{k} = repmat(l, q, 1); J{k} = kron(q*(k-1)+(1:q)', ones(numel(l),1));
  end
  T = sparse(vertcat(I{:}), vertcat(J{:}), vertcat(W{:}), n, q*na);
  DA = spdiags(1./full(diag(A)), 0, n, n)*A; x = ones(n,1) + sin((1:n)');
  for k = 1:15, y = DA*x; rho = norm(y)/norm(x); x = y; end
  P = T - 1.2/rho*(DA*T);
end
