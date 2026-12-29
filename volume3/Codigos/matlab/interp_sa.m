function P = interp_sa(A, teta)
% Interpolação por agregação suavizada.
  if nargin < 2, teta = 0.25; end
  n = size(A,1); T = sparse(1:n, agrega(fortes(A, teta)), 1);
  DA = spdiags(1./full(diag(A)),0,n,n)*A; rho = full(max(sum(abs(DA),2)));
  P = T - 4/3/rho*(DA*T);
end
