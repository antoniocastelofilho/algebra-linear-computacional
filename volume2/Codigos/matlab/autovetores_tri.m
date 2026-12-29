function X = autovetores_tri(T)
% Autovetores de T triangular superior com diagonal de
% entradas distintas: T*X = X*diag(diag(T)).
  n = size(T,1);  X = eye(n);
  for k = 2:n
    i = 1:k-1;
    X(i,k) = -(T(i,i) - T(k,k)*eye(k-1)) \ T(i,k);
    X(:,k) = X(:,k) / norm(X(:,k));
  end
end
