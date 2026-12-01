#pragma once
#include <array>
#include <vector>

#include "cuda_util.cuh"
#include "topology.hpp"

namespace acemd {

// A rigid group for M-SHAKE: up to 5 atoms and 4 distance constraints between them
// (constraint k joins local atoms a[k] and b[k]). Water: O-H1, O-H2, H1-H2. Other groups: a star of 1-4
// constraints around one atom.
struct ConstraintCluster {
  int atom[5];
  float d2[4];
  unsigned char a[4], b[4];
  int nAtoms, nCons;
  int isWater;
};

struct ConstraintSetup {
  std::vector<ConstraintCluster> clusters;
  std::vector<char> bondConstrained;   // per topology bond
  std::vector<char> angleRigid;        // per topology angle (H-O-H of a rigid water)
  int nConstraints = 0;
  int nWaters = 0;
};

// From an explicit constraint list (i, j, distance in A), e.g. an OpenMM System: triangles of three mutually
// constrained atoms are rigid waters (SETTLE), the rest must be stars of 1-4 constraints around one atom (M-SHAKE).
ConstraintSetup setup_constraints_explicit(const Topology& top, const std::vector<std::array<double, 3>>& constraints);

// Rigid waters: SETTLE (analytic). Hydrogen groups: ACEMD 2's M-SHAKE (Krautler, van Gunsteren &
// Hunenberger 2001). Positions and velocities.
class Constraints {
 public:
  Constraints(const std::vector<ConstraintCluster>& clusters, double dtAkma, int natoms = 0,
              bool allowSpecializedDrift = false);
  // Positions: constrain `pos` (in place) along the bond vectors of `oldPos`; velocities get
  // the constraint displacement / dt.
  void positions(float4* pos, const float4* oldPos, float4* vel, cudaStream_t s);
  // middle.on: LangevinMiddle kick + drift (the step counter is then advanced by Integrator::middle_finish)
  // posLo: mixed-precision low words of the positions (nullptr in single precision).
  void kick_drift(float4* pos, float4* posLo, float4* vel, const float4* force, unsigned long long* step, cudaStream_t s,
                  int* resetFlag = nullptr, const MiddleParams& middle = MiddleParams{});
  // Velocities: remove the components along the constrained bonds.
  void velocities(const float4* pos, float4* vel, cudaStream_t s);
  // Number of clusters that failed to converge since the last call. Synchronises `s`.
  int failures(cudaStream_t s);

 private:
  int n_;
  DeviceBuffer<int> freeAtoms_;
  float dt_;
  int first_[6] = {0, 0, 0, 0, 0, 0};
  int waterMshake_ = 0;  // 1 M-SHAKE, 0 SETTLE, -1 double-precision SETTLE;  // cluster ranges: water, then 1..4 hydrogens
  bool specializeDrift_ = false;
  DeviceBuffer<ConstraintCluster> clusters_;
  DeviceBuffer<int> failed_;
};

}  // namespace acemd
