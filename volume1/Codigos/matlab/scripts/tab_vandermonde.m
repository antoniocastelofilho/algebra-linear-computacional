% Tabelas de ajuste polinomial (Capítulo 5): centralização,
% QR x equações normais, e o Exercício com pontos em [-1,1].
addpath('..');
t = (2000:2020)';  A = [ones(21,1) t];
Ac = [ones(21,1) t - mean(t)];
printf('centralizacao: kappa(A) = %.2g, kappa(Ac) = %.2g\n', ...
       cond(A), cond(Ac));
m = 100;  t0 = linspace(0, 1, m)';
for intervalo = 1:2
  if intervalo == 1, t = t0; else, t = 2*t0 - 1; end
  printf('\nintervalo %d\n grau  kappa_2    QR        normais\n', intervalo);
  for grau = [5 10 14]
    A = t .^ (0:grau);  c = ones(grau+1,1);  y = A*c;
    cq = mq_householder(A, y);
    try
      G = cholesky_simples(A'*A);
      cn = subst_regressiva(G', subst_progressiva(G, A'*y));
      en = sprintf('%9.2e', norm(cn - c)/norm(c));
    catch
      en = 'Cholesky falha';
    end
    printf('%4d  %9.2e  %9.2e  %s\n', grau, cond(A), ...
           norm(cq - c)/norm(c), en);
  end
end
