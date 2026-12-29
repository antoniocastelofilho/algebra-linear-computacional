function f = forcas_barragem(P, T, peso, h)
% Forças nos pontos da malha: peso próprio, em kN/m^3, e pressão da
% água na face x = 0, com nível h, em metros.
  f = zeros(2*size(P,1), 1);
  for k = 1:size(T,1)
    t = T(k,:);
    a = det([ones(3,1) P(t,:)]) / 2;   % área
    f(2*t) = f(2*t) - peso*a/3;
  end
  m = find(P(:,1) == 0);               % face de montante
  y = P(m,2);
  q = 9.81 * max(h - y, 0);            % pressão
  for k = 1:length(m)-1
    d = y(k+1) - y(k);
    f(2*m(k)-1) = f(2*m(k)-1) + d*(2*q(k) + q(k+1))/6;
    f(2*m(k+1)-1) = f(2*m(k+1)-1) + d*(q(k) + 2*q(k+1))/6;
  end
end
