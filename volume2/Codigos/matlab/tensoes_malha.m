function S = tensoes_malha(P, T, C, U)
% Tensões nos triângulos T, com C a matriz de Hooke. U tem um vetor
% de deslocamentos por coluna, e S(:,k,j) contém sigma_x, sigma_y e
% tau no triângulo k.
  S = zeros(3, size(T,1), size(U,2));
  for k = 1:size(T,1)
    t = T(k,:);
    g = reshape([2*t-1; 2*t], 6, 1);
    [~, CB] = triangulo_elastico(P(t,:), C);
    S(:,k,:) = reshape(CB * U(g,:), 3, 1, size(U,2));
  end
end
