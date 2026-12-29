function [B, d] = equilibra(A)
% B = diag(d)*A, com d(i) a potência de 2 mais próxima (em
% escala logarítmica) do inverso da soma da linha i de |A|.
  d = 2 .^ (-round(log2(sum(abs(A), 2))));
  B = d .* A;
end
