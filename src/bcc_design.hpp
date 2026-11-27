#pragma once
#include <vector>

namespace acemd {

// LJ-PME dispersion influence on the same BCC lattice and assignment (si) as the Coulomb mesh; see bcc_design.cpp.
struct BccDispersion {
  std::vector<double> plus, minus;  // parity influence functions, N x N x (N/2+1), G(0) = 0
  double selfPerC2 = 0;             // constant energy per c_i^2 (self term + mean mesh self-energy correction)
  double zeroMode = 0;              // constant energy per (sum c)^2 (the k = 0 term)
};
BccDispersion design_bcc_dispersion(const double* L, const std::vector<double>& si, double beta, int N = 32);

}  // namespace acemd
