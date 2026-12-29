% Ponte de Wheatstone (Capítulo 5).
addpath('..');
de = [1 1 2 2 3 0];  para = [2 3 3 0 0 1];  f = zeros(3,1);
u = [0 0 0 0 0 10]';  r = [1 2 1 2 1 1]';
[z, v] = rede_eletrica(de, para, r, u, f);
printf('correntes:  %s\npotenciais: %s\n', mat2str(z',6), mat2str(v',6));
B = [1 -1 0; 1 0 -1; 0 1 -1; 0 1 0; 0 0 1; -1 0 0];
K = [diag(r) B; B' zeros(3)];  [L, D, p] = ldlt_bk(K);  ev = eig(D);
printf('inercia de K: (%d, %d)\n', sum(ev > 0), sum(ev < 0));
L = B' * diag(1./r) * B
G = cholesky_simples(L);
G = chol_subtrai(G, [0; 1; -1] / sqrt(r(3)));      % retira o ramo 3
w = subst_regressiva(G', subst_progressiva(G, f - B'*(u./r)));
printf('sem o ramo 3: v = %s\n', mat2str(w',6));
for d = [1e-4 1e-8 1e-12 1e-15 0]                  % ramo 3 quase em curto
  r(3) = d;  z = rede_eletrica(de, para, r, u, f);
  zn = NaN;
  if d > 0
    G = cholesky_simples(B' * diag(1./r) * B);
    w = subst_regressiva(G', subst_progressiva(G, f - B'*(u./r)));
    zn = (w(2) - w(3)) / d;
  end
  % valor exato, calculado à mão em função de d
  printf('r3 = %.0e: z3 (K) = %.15g, z3 (potenciais) = %.10g\n', d, z(3), zn);
end
