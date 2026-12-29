function [T, Q] = schur_complexa(T, Q)
% Da forma de Schur real à complexa: uma rotação para
% cada bloco de ordem 2.
  for k = 1:size(T,1)-1
    if T(k+1,k) ~= 0
      i = k:k+1;  mu = eig(T(i,i));
      G = rot_c(mu(1) - T(k+1,k+1), T(k+1,k));
      T(i,k:end) = G * T(i,k:end);
      T(1:k+1,i) = T(1:k+1,i) * G';
      Q(:,i) = Q(:,i) * G';
      T(k+1,k) = 0;
    end
  end
end
