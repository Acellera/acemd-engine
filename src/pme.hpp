#pragma once
#include <cufft.h>

#include <array>
#include <vector>

#include "cuda_util.cuh"
#include "prolate.hpp"

namespace acemd {

// Ewald coefficient such that erfc(alpha * rc) / rc == tolerance (as ACEMD 2 / NAMD).
double ewald_coefficient(double cutoff, double tolerance);
// Smallest even 2,3,5,7-smooth size >= ceil(length / spacing).
int pme_grid_size(double length, double spacing);

// ACEMD 2's smooth PME (pme/: NAMD-derived, 4th-order B-splines, orthorhombic box):
//  1. scale coordinates to grid units (origin at the box centre, as NAMD's lattice)
//  2. occupancy: each atom claims its grid cell with atomicCAS; losers go to an overflow list
//  3. accumulate: each grid point gathers the spline weights of the atoms in the 4x4x4 cells
//     whose stencil covers it (no atomics); then overflow atoms are added with atomics
//  4. in-place real-to-complex FFT on the padded grid (K1 x K2 x 2(K3/2+1))
//  5. reciprocal-space kernel: one block per (k1,k2), one thread per k3, separable
//     exponential and B-spline modulus tables (NAMD PmeKSpace)
//  6. complex-to-real FFT, then per-atom force interpolation
struct BccGatherPlan {
  int cell[12];
  int raw[2][3],wrapped[2][3];
};
class Pme {
 public:
  // esp: use the ESP (prolate) split's mesh kernel and self energy instead of the Gaussian ones
  Pme(const std::vector<double>& charge, std::array<int, 3> grid, double alpha, const std::array<double, 3>& box,
      const EspSplit* esp = nullptr, bool flexSpread = false, bool allowGatherPlan = false);
  ~Pme();
  Pme(const Pme&) = delete;
  Pme& operator=(const Pme&) = delete;

  // Assigns forceScale * F_recip to `force` (if withForce); adds E_recip to energy[kERecip].
  // Atoms are read in cell order from the nonbonded cell arrays (current positions and charges).
  void compute(const CellView& cv, const Box& box, float3* force, bool withForce, double* energy, bool withEnergy,
               float forceScale, cudaStream_t s, bool gridCleared = false);
  // For two mutually exclusive scatter launches using one precleared grid.
  // The caller must join both submissions before finish_spread().
  bool supports_guarded_spread(const CellView& cv, const Box& box) const;
  void guarded_spread(const CellView& cv, const Box& box, cudaStream_t s, const int* rebuild, bool onRebuild);
  void finish_spread(const CellView& cv, const Box& box, float3* force, cudaStream_t s);
  bool needs_grid_clear() const { return espP_ > 0; }
  void clear_grid(cudaStream_t s) { qarr_.zero(s); if (dispOn_) qarrD_.zero(s); }
  // LJ-PME dispersion in the same BCC pass (same weights; second grid, influence and force term). Only on the
  // production exact-moment 32^3 BCC path (supports_dispersion()). c: per-atom geometric coefficients.
  bool supports_dispersion() const;
  void enable_dispersion(const std::vector<float>& c, const std::vector<double>& plus, const std::vector<double>& minus,
                         double constantEnergy);
  // dispersion constant energy (self, k = 0 and mean mesh self-energy terms), kcal/mol; reported with VDW
  double dispersion_constant_energy() const { return dispConstant_; }
  // Box change (barostat). The BCC design only allows isotropic scaling of its box, under which it is exact
  // (influence and constant energy scale as 1/s; the caller scales the direct-space support by s). The other
  // mesh kernels take the box at launch.
  void set_box(const std::array<double, 3>& box, cudaStream_t s);
  // Self energy (ACEMD 2: -alpha/sqrt(pi) sum q^2), kcal/mol.
  double constant_energy() const { return selfEnergy_; }
  std::array<int, 3> grid() const { return K_; }

 private:
  // charges onto the grid; then FFTs, reciprocal sum and forces
  void spread(const CellView& cv, const Box& box, cudaStream_t s, bool gridCleared,
              const int* rebuild = nullptr, bool onRebuild = false);
  void finish(const CellView& cv, const Box& box, float3* force, bool withForce, double* energy, bool withEnergy, float forceScale,
              cudaStream_t s);

  int n_;
  std::array<int, 3> K_;
  int dim3_;
  double alpha_, volume_;
  float espYScale_ = 0.0f;  // ESP: y = |m| * 2 pi rc / cs (0 = Gaussian split)
  bool bcc_ = false, bccSI_ = false;
  DeviceBuffer<float4> bccBlend_;
  DeviceBuffer<float2> bccPackedGreen_;
  int bccFFT_ = 0, bccSpread_ = 2, bccGather_ = 3;
  int bccGatherBox_ = 0;
  bool bccGatherProbe_ = false;
  bool flexSpread_ = false;
  bool gatherPlanEnabled_ = false;
  DeviceBuffer<BccGatherPlan> gatherPlan_;
  int3 gatherPlanCells_{};
  float3 gatherPlanMargin_{};
  int gatherPlanKey_ = 0;

  template<int N,int T,int BX,int BY,int TX,int TY,bool Paired>
  bool planned_gather(int key, CellView cv, float3 gs, float3 margin, const float* q,
                      float scal, float3* force, bool withEnergy,cudaStream_t s);
  int espP_ = 0;            // ESP prolate mesh window of P points (0 = B-splines)
  int espTile_ = 0;         // edge of the spreading tile
  int espBrick_ = 2;        // cells per spreading block edge (ACEMD_ESP_BRICK)
  double selfEnergy_, selfEnergy0_ = 0;
  std::array<double, 3> designBox_{};
  DeviceBuffer<float4> blendOrig_;   // BCC influence for designBox_ (made on the first box change)
  DeviceBuffer<float2> greenOrig_;
  float3 origin_;
  DeviceBuffer<float> charge_;       // q * sqrt(C)
  DeviceBuffer<float4> scaled_;      // grid coordinates + charge
  DeviceBuffer<int> occupancy_;      // K1*K2*K3: atom + 1 or 0
  DeviceBuffer<int> overflow_;       // overflow atoms
  DeviceBuffer<int> overflowLen_;
  bool dispOn_ = false;
  double dispConstant_ = 0;
  DeviceBuffer<float> qarrD_, coefD_;
  DeviceBuffer<float4> bccBlendD_;
  DeviceBuffer<float2> bccPackedGreenD_;
  DeviceBuffer<float> qarr_;         // K1 * K2 * dim3 (padded, in-place FFT)
  DeviceBuffer<float2> packedScratch_, packedRoots_;
  DeviceBuffer<int4> packedTasks_;
  DeviceBuffer<float> bm_;           // B-spline moduli 1/|b|^2: K1 + K2 + K3
  DeviceBuffer<float> exp_;          // exp(-(pi m / beta)^2) per dimension: (K1/2+1) + (K2/2+1) + (K3/2+1)
  cufftHandle fwd_ = 0, bwd_ = 0;
};

}  // namespace acemd
