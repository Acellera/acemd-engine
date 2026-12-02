#pragma once
#include <array>
#include <vector>

#include <cufft.h>

#include "cuda_util.cuh"

namespace acemd {

// Reciprocal part of LJ-PME (dispersion Ewald, Essmann et al. 1995; the convention of OpenMM's LJPME):
// geometric-combination coefficients c_i (C6_ij = c_i c_j, c_i = sqrt(B_ii) with B = 4 eps sigma^6),
//   E_rec  = -(pi^(3/2) beta^3 / (2V)) sum_m f(pi |m| / beta) |S(m)|^2,  S(m) = sum_i c_i exp(2 pi i m.r_i),
//   f(b)   = [(1 - 2b^2) exp(-b^2) + 2 b^3 sqrt(pi) erfc(b)] / 3   (m = 0 included, f(0) = 1/3),
//   E_self = +beta^6/12 sum_i c_i^2.
// The direct space adds C6_ij (1 - g(beta r)) / r^6, g(x) = exp(-x^2)(1 + x^2 + x^4/2), to every listed,
// excluded and 1-4 pair, which removes the mesh's long-range part inside the cutoff. Smooth PME: B-splines of
// order 4 or 5, cuFFT, its own grid; forces are written as three planes of n floats (like the other parts).
class DispPme {
 public:
  // coulomb: ordinary Coulomb PME instead (c_i = q_i sqrt(Coulomb constant); influence exp(-pi^2 m^2/beta^2)/(pi V m^2),
  // self energy -beta/sqrt(pi) sum c^2; like OpenMM no neutralising-background energy for a net charge)
  // box: edge lengths, or the diagonal of the reduced triclinic vectors with tilt (b.x, c.x, c.y)
  DispPme(const std::vector<float>& c, std::array<int, 3> grid, double beta, const std::array<double, 3>& box,
          const std::vector<float4>* pos = nullptr, int order = 5, bool coulomb = false,
          const std::array<double, 3>& tilt = {0, 0, 0});
  // influence and constants for a new box (host, small grids)
  void set_box(const std::array<double, 3>& box, const std::array<double, 3>& tilt = {0, 0, 0});
  bool coulomb() const { return coulomb_; }
  void set_deterministic(bool on) { if (on) { gridFixed_.resize(grid_.size()); gridFixed_.zero(); } else gridFixed_.resize(0); }
  ~DispPme();
  DispPme(const DispPme&) = delete;
  DispPme& operator=(const DispPme&) = delete;

  // pos: atom positions (prmtop order); force: 3 x n floats (overwritten); energy: += E_rec when withEnergy
  void compute(const CellView& cv, const float4* pos, float3* force, double* energy, bool withEnergy, cudaStream_t s);
  void spread_and_kspace(const CellView& cv, const float4* pos, double* energy, bool withEnergy, cudaStream_t s);
  void gather(const CellView& cv, const float4* pos, float3* force, cudaStream_t s);
  bool uses_live_gather(const CellView& cv) const { return nActive_ > 0 && cv.nSlots > 0; }
  double constant_energy() const { return selfEnergy_; }
  const std::array<int, 3>& grid() const { return K_; }

 private:
  void make_influence(const std::array<double, 3>& box);
  int n_, order_, nActive_ = 0;
  bool coulomb_ = false;
  double sumC_ = 0, sumC2_ = 0;
  DeviceBuffer<int> active_;  // atoms with a dispersion coefficient (others never change the mesh)
  std::array<int, 3> K_;
  double beta_, volume_, selfEnergy_ = 0;
  float3 invL_, rOff_ = make_float3(0.f, 0.f, 0.f);  // reciprocal box: diagonal, (R10, R20, R21)
  std::array<double, 3> tilt_{0, 0, 0};
  DeviceBuffer<float> c_, grid_, influence_;
  DeviceBuffer<unsigned long long> gridFixed_;  // deterministic spread
  DeviceBuffer<float2> spectrum_;
  cufftHandle fwd_ = 0, bwd_ = 0;
};

// beta and grid for a cutoff and box (OpenMM-style choice from a relative error tolerance).
double dispersion_beta(double cutoff, double tolerance);
// OpenMM's PME grid: ceil(2 alpha L / (3 tol^(1/5))), rounded up to a 2,3,5,7-smooth size
std::array<int, 3> openmm_pme_grid(const std::array<double, 3>& box, double alpha, double tolerance);
std::array<int, 3> dispersion_grid(const std::array<double, 3>& box, double beta, double tolerance);

}  // namespace acemd
