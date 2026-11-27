#pragma once
#include <array>
#include <string>
#include <vector>

#include "cuda_util.cuh"
#include "engine_input.hpp"

namespace acemd {

// ACEMD 4 positional restraints (flat-bottom harmonic, time-dependent force constant), as acemd/restraints.py:
//   E = k(step) * sum_axes max(0, d)^2  (no factor 1/2; k in kcal/mol/A^2)
//   d = |x - c|_periodic - w/2 (axis x), d = (x - c) - w/2 (+x), d = (c - x) - w/2 (-x)
// The centre c is each atom's reference position (Atoms), a fixed point + offset (Point), or the centre of mass of
// another selection + offset (Selection: the reaction force is spread over that group by mass).
// k(step) interpolates the setpoints linearly; after the last it stays. Selections, centres and widths are resolved
// by the Python layer (RestraintSpec).
class Restraints {
 public:
  Restraints(const std::vector<RestraintSpec>& specs, int natoms);
  int count() const { return nRestraints_; }
  // Forces into `force` (3 planes of n floats, overwritten); energies added to energy[r] for restraint r.
  // The step for k is *stepPtr - stepOffset (clamped at 0). pos are wrapped; images[i] * L unwraps them.
  void compute(const float4* pos, const int4* images, const Box& box, float3* force, double* energy, bool withEnergy,
               const unsigned long long* stepPtr, long long stepOffset, cudaStream_t s);
  double k_at(int r, long step) const;  // host copy, for the log
  void set_deterministic(bool on);

 private:
  int n_, nRestraints_ = 0, nEntries_ = 0, nCom_ = 0;
  std::vector<std::vector<std::pair<long, double>>> setpoints_;
  DeviceBuffer<int> entryAtom_, entryRestraint_;
  DeviceBuffer<float4> entryRef_;        // centre for Atoms entries (xyz)
  DeviceBuffer<int4> rAxes_;             // per restraint: axis mode (0 off, 1 both, 2 +, 3 -), w = centre kind
  DeviceBuffer<float4> rHalfWidth_, rOffset_, rPoint_;
  DeviceBuffer<int2> rSetRange_;         // [first, end) into the setpoint arrays
  DeviceBuffer<long long> spStep_;
  DeviceBuffer<float> spK_;
  DeviceBuffer<int> rComSlot_;           // per restraint: COM group slot or -1
  DeviceBuffer<int2> comRange_;          // per COM group: [first, end) into comAtom_
  DeviceBuffer<int> comAtom_;
  DeviceBuffer<float> comWeight_;        // m_i / M
  DeviceBuffer<int> comGroupOf_;         // group of each entry of comAtom_
  DeviceBuffer<double> comPos_;          // 3 per group
  DeviceBuffer<float> comForce_;         // 3 per group: total force on the centre (reaction)
  DeviceBuffer<unsigned long long> fixed_;
};

}  // namespace acemd
