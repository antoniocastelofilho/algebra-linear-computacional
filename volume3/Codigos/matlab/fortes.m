function S = fortes(A, teta)
% Conexões fortes: S(i,j) = 1 se -a_ij >= teta*max_k(-a_ik).
  n = size(A,1); [i,j,v] = find(A); v = -v; v(i==j) = 0;
  maior = accumarray(i, max(v,0), [n 1], @max);
  s = v > 0 & v >= teta*maior(i); S = sparse(i(s), j(s), 1, n, n);
end
