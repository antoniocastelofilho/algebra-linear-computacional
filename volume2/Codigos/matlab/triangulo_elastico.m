function [Ke, S, a] = triangulo_elastico(X, C)
% Rigidez Ke = a*B'*C*B de um triângulo elástico de espessura 1,
% com vértices nas linhas de X. Devolve também S = C*B, que dá as
% tensões, e a área a.
  V = [ones(3,1) X];
  a = det(V) / 2;
  g = inv(V);  g = g(2:3,:);   % gradientes das phi_i
  B = zeros(3,6);
  B(1,1:2:6) = g(1,:);         % u_x
  B(2,2:2:6) = g(2,:);         % v_y
  B(3,1:2:6) = g(2,:);         % u_y + v_x
  B(3,2:2:6) = g(1,:);
  S = C*B;
  Ke = a * B' * S;
end
