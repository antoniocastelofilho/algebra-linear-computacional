function K = monta_tijolos(P, T, Y, nu)
% Matriz de rigidez; as incógnitas do ponto i são 3i-2, 3i-1 e 3i.
  ne = size(T,1); I = zeros(576,ne); J = I; V = I;
  for e = 1:ne
    t = T(e,:); g = 3*(t-1) + (1:3)'; g = g(:);
    V(:,e) = reshape(tijolo_elastico(P(t,:), Y(e), nu), [], 1);
    I(:,e) = repmat(g, 24, 1); J(:,e) = kron(g, ones(24,1));
  end
  K = sparse(I(:), J(:), V(:), 3*size(P,1), 3*size(P,1));
end
