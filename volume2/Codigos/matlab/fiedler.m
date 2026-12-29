function [v, lam] = fiedler(W)
% Vetor de Fiedler do grafo com matriz de adjacência W
% (simétrica): 2o menor autovalor do laplaciano.
  n = size(W,1);  L = diag(sum(W,2)) - W;
  [a, b, Q] = tridiag_hous(full(L));
  [d, Q] = qr_tridiag(a, b, Q);
  [d, i] = sort(d);  lam = d(2);  v = Q(:,i(2));
end
