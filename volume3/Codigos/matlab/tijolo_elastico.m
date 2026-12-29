function [K, S] = tijolo_elastico(X, Y, nu)
% Rigidez de um tijolo elástico, com vértices nas linhas de X (8 x 3), e
% a matriz C*B no centro. No Python, a mesma função trata todos os tijolos.
  [i,j,k] = ndgrid([-1 1]); s = [i(:), j(:), k(:)];
  C = diag([(1-nu)*ones(1,3), (0.5-nu)*ones(1,3)]);
  C(1:3,1:3) = C(1:3,1:3) + nu*(1 - eye(3)); C = Y*C/((1+nu)*(1-2*nu));
  K = zeros(24); pts = [s/sqrt(3); 0 0 0];
  for r = 1:9
    q = 1 + s.*pts(r,:); d = s.*q(:,[2 1 1]).*q(:,[3 3 2])/8;
    J = d'*X; g = J\d'; B = zeros(6,24);
    for i = 1:3
      j = mod(i,3) + 1; B(i,i:3:24) = g(i,:);
      B(3+i,i:3:24) = g(j,:); B(3+i,j:3:24) = g(i,:);
    end
    S = C*B; if r < 9, K = K + det(J)*(B'*S); end
  end
end
