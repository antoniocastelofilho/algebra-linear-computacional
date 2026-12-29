% Exemplo de compressão de imagens pela SVD (Capítulo 5).
% Gera a imagem sintética, a tabela de erros e as figuras.
addpath('..');
n = 200;  [X, Y] = meshgrid(1:n, 1:n);
A = 0.5 + 0.3 * sin(2*pi*4*X/n) .* sin(2*pi*3.5*Y/n);  % ondulado
A((X-100).^2 + (Y-100).^2 <= 50^2) = 0.9;               % disco
A(21:80, 136:175) = 0.1;                                % retângulo
s = svd(A);
printf('  k   erro_F   erro_2 - sigma_{k+1}   memoria\n');
for k = [1 5 10 20 40]
  Ak = aproximacao_posto(A, k);
  printf('%3d  %7.4f  %9.1e  %5.0f%%\n', k, ...
         norm(A - Ak, 'fro')/norm(A, 'fro'), ...
         norm(A - Ak) - s(k+1), 100*k*(2*n+1)/n^2);
end
pasta = fullfile('..', '..', '..', 'Figuras');
imwrite(A, fullfile(pasta, 'svd_imagem_orig.png'));
for k = [5 20]
  Ak = min(max(aproximacao_posto(A, k), 0), 1);
  imwrite(Ak, fullfile(pasta, sprintf('svd_imagem_%d.png', k)));
end
