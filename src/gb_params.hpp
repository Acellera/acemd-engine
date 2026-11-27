// Generalized Born parameters (see gb.hpp), shared by the OpenMM XML reader and the engine
#pragma once
#include <vector>

namespace acemd {

struct GbParams {
  int model = 0;               // 1 HCT, 2 OBC (alpha, beta, gamma)
  double alpha = 0, beta = 0, gamma = 0;
  double soluteDielectric = 1.0, solventDielectric = 78.5;
  double saEnergy = 28.3919551;  // kJ/mol/nm^2 (4 pi x 2.25936), 0: no surface term
  double probe = 0.14;           // nm
  double offset = 0.009;         // nm
  double cutoff = 0;             // nm, 0: none
  std::vector<double> charge, offsetRadius, scaledRadius;  // e, nm (or = radius - offset, sr = scale x or)
};

}  // namespace acemd
