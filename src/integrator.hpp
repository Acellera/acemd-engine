#pragma once
#include <cstdint>

#include "cuda_util.cuh"

namespace acemd {

// Integrators as ACEMD 4/OpenMM: velocity Verlet (NVE, no thermostat) and LangevinMiddle (thermostat).
// Units: A, amu, kcal/mol, time in AKMA units. vel.w holds the inverse mass (0 = fixed atom).
//   kick_drift : v += dt/2 F/m ; x_old = x ; x += dt v   (LangevinMiddle: kick, drift/2, O step, drift/2)
//   kick       : v += dt/2 F/m                         (NVE)
class Integrator {
 public:
  Integrator(int natoms, double dtAkma, double gammaPerPs, double timestepFs, double temperature, uint64_t seed);

  void kick_drift(float4* pos, float4* posOld, float4* vel, const float4* force, cudaStream_t s, int* resetFlag = nullptr,
                  float4* posLo = nullptr);  // posLo: mixed-precision low words (nullptr: single precision)
  // NVE second half kick, fused with summing the force pieces (the total is stored for the next kick_drift).
  // The uniform translational mode is retained internally until a state observation.
  void kick(float4* vel, const ForceParts& fp, cudaStream_t s);
  void set_step(uint64_t step, cudaStream_t s);
  unsigned long long* step_data() { return step_.data(); }
  // LangevinMiddle (with a thermostat): the O step is applied inside the kick-drift (Constraints::kick_drift or
  // kick_drift; random numbers keyed on (seed, atom, step)) and middle_finish ends the step.
  bool middle() const { return gammaDt_ > 0.0f; }
  MiddleParams middle_params() const;
  void middle_finish(const ForceParts& fp, cudaStream_t s);

  // Remove centre-of-mass momentum (standalone, e.g. on the initial velocities).
  void remove_com_motion(float4* vel, cudaStream_t s);
  double kinetic_energy(const float4* vel, cudaStream_t s);  // synchronises `s`

 private:
  int n_;
  float dt_;        // AKMA
  float gammaDt_;   // damping (1/ps) * timestep (ps)
  float kT_;
  uint64_t seed_;
  DeviceBuffer<double> sums_;      // [4]: kinetic energy
  DeviceBuffer<float4> partial_;   // per-block momentum and mass
  DeviceBuffer<unsigned long long> step_;
};

}  // namespace acemd
