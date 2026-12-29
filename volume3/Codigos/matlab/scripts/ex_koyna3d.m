% Barragem de Koyna em 3D, n = 7, com a faixa de rocha fraca (Seção 9.6).
addpath(fileparts(fileparts(mfilename('fullpath'))));
[P, T] = malha_koyna3d(7); c = squeeze(mean(reshape(P(T',:), 8, [], 3), 1));
Y = 31027e3*ones(size(T,1),1); r = c(:,2) < 0; Y(r) = Y(r)/2;
Y(r & c(:,3) > 40 & c(:,3) < 60) = 31027e3/20;
K = monta_tijolos(P, T, Y, 0.15); f = forcas_koyna3d(P, T, 2643*9.81/1000, 91.75);
fixo = P(:,2) < -70+1e-6 | P(:,1) < -70+1e-6 | P(:,1) > 140-1e-6;
l = find(kron(~fixo, ones(3,1))); A = K(l,l); V = rigidos(P);
assert(norm(K*V, 1) < 1e-8*norm(K, 1)); V = V(l,:);
fprintf('incógnitas %d, peso %.2f e empuxo %.2f MN/m\n', numel(l), -sum(f(2:3:end))/1e5, sum(f(1:3:end))/1e5);
for q = [3 6]
  H = hierarquia_rigida(A, V(:,1:q), 3, 400);
  [x, k] = gradprec(@(v) A*v, @(r) ciclo(H, r, 0*r, 1, 1, 1/3), f(l), 0*l, 1e-8, 500);
  U = zeros(size(f)); U(l) = x; i = find(P(:,2) > 103-1e-6 & abs(P(:,1)) < 1e-9);
  fprintf('%d vetores: %d passos, crista %.2f mm, resíduo %.1e\n', q, k, 1000*U(3*i(6)-2), norm(f(l)-A*x)/norm(f(l)));
end
