% Exemplo da matriz de Läuchli (Capítulo 4).
addpath('..');
e = 1e-8;
A = [1 1 1; e 0 0; 0 e 0; 0 0 e];
printf('kappa_2(A) = %.2e\n', cond(A));
[Q, R] = gram_schmidt(A, false);
printf('GS classico:   %.2g\n', norm(eye(3) - Q'*Q));
printf('angulo entre q2 e q3: %.1f graus\n', ...
       acosd(Q(:,2)'*Q(:,3)));
[Q, R] = gram_schmidt(A, true);
printf('GS modificado: %.2g\n', norm(eye(3) - Q'*Q));
[Q, R] = qr_householder(A);
printf('Householder:   %.2g\n', norm(eye(4) - Q'*Q));
