% Exemplo de componentes principais (Capítulo 5).
randn('seed', 1);
m = 200;  s = randn(m,1);
X = [5 -1 2] + s*[2 1 -1] + 0.2*randn(m,3);
Xc = X - mean(X);
[U, S, V] = svd(Xc, 'econ');  sv = diag(S);
v1 = V(:,1) * sign(V(1,1));
printf('valores singulares: %.1f %.1f %.1f\n', sv);
printf('fracao explicada: %.1f%%\n', 100*sv(1)^2/sum(sv.^2));
printf('v1 = (%.3f, %.3f, %.3f)\n', v1);
