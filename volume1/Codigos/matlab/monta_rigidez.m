function K = monta_rigidez(P, T, C)
% Matriz de rigidez K, soma das rigidezes dos triângulos T, com
% vértices nas linhas de P. As incógnitas do ponto i são 2i-1
% (horizontal) e 2i (vertical).
  m = size(T,1);  N = 2*size(P,1);
  I = zeros(36,m);  J = I;  V = I;
  for k = 1:m
    Ke = triangulo_elastico(P(T(k,:),:), C);
    g = reshape([2*T(k,:)-1; 2*T(k,:)], 6, 1);
    I(:,k) = repmat(g, 6, 1);          % Z_e' * Ke * Z_e
    J(:,k) = kron(g, ones(6,1));
    V(:,k) = Ke(:);
  end
  K = sparse(I(:), J(:), V(:), N, N);  % soma tudo
end
