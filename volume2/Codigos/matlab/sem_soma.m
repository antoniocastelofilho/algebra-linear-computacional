function [A, S] = sem_soma(A, S, beta, i, k)
% Semelhança L*A*inv(L), com L = I + beta*E_ik.
% Atualiza também S <- S*inv(L).
  A(i,:) = A(i,:) + beta * A(k,:);
  A(:,k) = A(:,k) - beta * A(:,i);
  S(:,k) = S(:,k) - beta * S(:,i);
end
