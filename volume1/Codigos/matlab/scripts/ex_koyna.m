% Barragem de Koyna (Capítulo 5): malhas e níveis do reservatório.
addpath('..');
Y = 31027e3;  nu = 0.15;  peso = 2643*9.81/1000;
C = Y/(1-nu^2) * [1 nu 0; nu 1 0; 0 0 (1-nu)/2];
niveis = [0 51.5 91.75 103];
for n = [8 16 32]
  [P, T] = malha_barragem(n);
  K = monta_rigidez(P, T, C);  m = 2*(n+1);
  F = zeros(size(K,1), 4);
  for k = 1:4
    F(:,k) = forcas_barragem(P, T, peso, niveis(k));
  end
  U = resolve_apoiado(K, F, m);
  R = K*U - F;                      % reações na base
  printf('n = %2d: crista (mm) =', n);
  printf(' %7.3f', 1000*U(end-m+1,:));
  printf('; reacao = %.2f MN\n', sum(R(2:2:m,3))/1000);
end
