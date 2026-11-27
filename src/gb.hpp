// Generalized Born implicit solvent (HCT, OBC1, OBC2) as OpenMM's GBSAOBCForce / the CustomGBForce expressions of
// openmm.app (Onufriev, Bashford and Case 2004; Hawkins, Cramer and Truhlar 1996):
//   I_i  = sum_j I(r_ij; or_i, sr_j)                  (Born integral, all pairs inside the cutoff, exclusions included)
//   B_i  = 1 / (1/or_i - tanh(a psi - b psi^2 + c psi^3) / R_i),  psi = I_i or_i, R_i = or_i + offset   (OBC)
//   B_i  = 1 / (1/or_i - I_i)                                                                           (HCT)
//   E    = sum_i [ -k q_i^2 / (2 B_i) + sa (R_i + probe)^2 (R_i / B_i)^6 ]
//        + sum_{i<j} -k q_i q_j (1/f_ij - 1/rc),  f_ij = sqrt(r^2 + B_i B_j exp(-r^2 / (4 B_i B_j))),
//   k = 138.935485 (1/eps_solute - 1/eps_solvent) kJ nm/mol. Non-periodic; computed in nm and kJ/mol, in double.
#pragma once
#include <cuda_runtime.h>

#include <vector>

#include "cuda_util.cuh"
#include "gb_params.hpp"

namespace acemd {

class GbForce {
 public:
  explicit GbForce(const GbParams& p);
  // pos: A; force: SoA float planes (3 x n), added to (kcal/mol/A); energy: += kcal/mol when withEnergy
  void compute(const float4* pos, float* force, double* energy, bool withEnergy, cudaStream_t s);

 private:
  int n_;
  GbParams p_;
  DeviceBuffer<double> q_, or_, sr_, B_, dBdI_, dEdB_;
};

}  // namespace acemd
