function m = massa_malha(P, T, rho)
% Diagonal da matriz de massa M de uma malha de triângulos T, com
% densidade rho e espessura 1: cada vértice recebe um terço da
% massa do triângulo.
  m = zeros(2*size(P,1), 1);
  for k = 1:size(T,1)
    t = T(k,:);
    a = det([ones(3,1) P(t,:)]) / 2;     % área
    m(2*t-1) = m(2*t-1) + rho*a/3;       % horizontal
    m(2*t) = m(2*t) + rho*a/3;           % vertical
  end
end
