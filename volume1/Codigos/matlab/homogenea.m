function M = homogenea(R, t)
% Matriz 4 x 4 que aplica a transformação linear R
% (3 x 3) e, em seguida, a translação t, em coordenadas
% homogêneas.
  M = [R, t(:); 0 0 0 1];
end
