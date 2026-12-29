function f = forcas_koyna3d(P, T, peso, h)
% Peso do concreto, em kN/m^3, e pressão da água na face x = 0, nível h.
  f = zeros(3, size(P,1)); [i,j,k] = ndgrid([-1 1]); s = [i(:), j(:), k(:)];
  y = P(:,2); muro = T(min(y(T),[],2) > -1e-9, :);
  for e = 1:size(muro,1)
    t = muro(e,:); X = P(t,:);
    for p = s'/sqrt(3)
      q = 1 + s.*p'; d = s.*q(:,[2 1 1]).*q(:,[3 3 2])/8;
      f(2,t) = f(2,t) - peso*det(d'*X)*prod(q,2)'/8;
    end
    if abs(X(1,1)) < 1e-9
      t = t([1 3 5 7]); X = P(t,:); a = (X(2,2)-X(1,2))*(X(3,3)-X(1,3))/4;
      u = [-1 -1; 1 -1; -1 1; 1 1];
      for p = u'/sqrt(3)
        N = prod(1 + u.*p', 2)/4; q = 9.81*max(h - X(:,2)'*N, 0);
        f(1,t) = f(1,t) + a*q*N';
      end
    end
  end
  f = f(:);
end
