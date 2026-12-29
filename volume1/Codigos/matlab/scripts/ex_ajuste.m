% Medida nova e ponto obrigatório no ajuste da parábola (Cap. 5).
addpath('..');
t = [-2 -1 0 1 2]';  y = [3 1 0 1 4]';
A = [ones(5,1) t t.^2];
[~, R] = qr_householder([A y]);           % R(4,4)^2 = ||r||^2
G = chol_soma(R(1:4,1:4)', [1; 3; 9; 8]); % chega o ponto (3,8)
c = subst_regressiva(G(1:3,1:3)', G(4,1:3)');
printf('com (3,8): c = %.4f %.4f %.4f, residuo = %.4f\n', c, abs(G(4,4)));
c2 = ajuste_polinomial([t; 3], [y; 8], 2);
printf('ajuste refeito: diferenca = %.1e\n', norm(c - c2));
c = mq_restricoes(A, y, [1 0 0], 0);      % p(0) = 0
printf('com p(0) = 0: c = %.4f %.4f %.4f\n', c);
