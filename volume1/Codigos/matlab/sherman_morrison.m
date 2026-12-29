function x = sherman_morrison(L, U, p, u, v, b)
% Resolve (A + u*v')*x = b a partir de A(p,:) = L*U,
% com O(n^2) flops (fórmula de Sherman-Morrison).
  % y e z resolvem A*y = b e A*z = u
  y = subst_regressiva(U, subst_progressiva(L, b(p)));
  z = subst_regressiva(U, subst_progressiva(L, u(p)));
  x = y - z * (v'*y) / (1 + v'*z);
end
