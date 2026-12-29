function V = rigidos(P)
% Os seis movimentos rígidos dos pontos P: três translações e três giros.
  n = size(P,1); V = zeros(3*n,6); X = P - mean(P,1);
  for i = 1:3, V(i:3:end,i) = 1; end
  V(1:3:end,4) = -X(:,2); V(2:3:end,4) = X(:,1);
  V(2:3:end,5) = -X(:,3); V(3:3:end,5) = X(:,2);
  V(3:3:end,6) = -X(:,1); V(1:3:end,6) = X(:,3);
end
