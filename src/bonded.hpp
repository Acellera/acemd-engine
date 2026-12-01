#pragma once
#include <vector>

#include "cuda_util.cuh"
#include "topology.hpp"

namespace acemd {

// Harmonic bonds and angles, periodic dihedrals (AMBER propers and impropers).
//
// Every term adds the force on each of its atoms to that atom's bonded force (float atomics);
// ACEMD 2 used one slot per (term, atom) summed per atom, which was slower on protein atoms.
class BondedForces {
 public:
  BondedForces(int natoms, const std::vector<Bond>& bonds, const std::vector<Angle>& angles,
               const std::vector<Dihedral>& dihedrals, bool allowCompact = false);
  // Evaluates all bonded terms into their force slots (one launch).
  void compute(const float4* pos, const Box& box, double* energy, bool withEnergy, cudaStream_t s);
  // total = sum of each atom's bonded slots + nonbonded (+ pme if non-null).
  void sum_forces(ForceParts parts, cudaStream_t s);
  // order-independent (fixed-point) accumulation, for bit-reproducible runs
  void set_deterministic(bool on);
  // CHARMM terms: Urey-Bradley, harmonic impropers, CMAP (energies in their own slots)
  void set_charmm(const Topology& top);
  // The same sum, done by the integrator's kick kernel.
  ForceParts force_parts(const float3* nonbonded, const float3* pme, float4* total,
                         const int* nbSlot, int nbStride) const {
    ForceParts fp{n_, slotCount_.data(), combined_.data(), nonbonded, pme, total, nbSlot, nbStride};
    fp.bondFirst = first_;
    fp.bondCount = count_;
    return fp;
  }

 private:
  int n_;
  int first_ = 0, count_;
  bool compact_ = false;
  DeviceBuffer<int2> bondAtoms_;
  DeviceBuffer<float2> bondParams_;     // k, r0
  DeviceBuffer<int4> angleAtoms_;
  DeviceBuffer<float2> angleParams_;    // k, theta0
  DeviceBuffer<int4> dihedAtoms_;
  DeviceBuffer<int2> dihedRanges_;
  DeviceBuffer<float4> dihedParams_;    // k, cos(phase), period, sin(phase)
  DeviceBuffer<int> slotCount_;         // per atom
  DeviceBuffer<float3> combined_;       // three force planes for the selected atom range
  DeviceBuffer<unsigned long long> fixed_;  // deterministic mode: 3 planes of fixed-point forces
  bool charmm_ = false;
  int nub_ = 0, nimp_ = 0, ncmap_ = 0;
  DeviceBuffer<int2> ubAtoms_;
  DeviceBuffer<float2> ubPrm_, impPrm_;
  DeviceBuffer<int4> impAtoms_, cmapA_, cmapB_;
  DeviceBuffer<int> cmapMap_, cmapSize_, cmapOffset_;
  DeviceBuffer<float> cmapCoef_;
};

}  // namespace acemd
