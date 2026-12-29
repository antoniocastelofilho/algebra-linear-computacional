function A = poisson3d(n)
% Matriz da equação de Poisson no cubo, malha n x n x n,
% sem o fator 1/h^2: 6 na diagonal e -1 nos vizinhos.
  e = ones(n,1);
  T = spdiags([-e 2*e -e], -1:1, n, n);
  I = speye(n);
  A = kron(I, kron(I, T)) + kron(I, kron(T, I)) ...
      + kron(T, kron(I, I));
end
