#pragma once
#include <array>
#include <memory>
#include <vector>

#include "bonded.hpp"
#include "config.hpp"
#include "engine_input.hpp"
#include "gb_params.hpp"
#include "constraints.hpp"
#include "integrator.hpp"
#include "io.hpp"
#include "nonbonded.hpp"
#include "pme.hpp"
#include "disp_pme.hpp"
#include "restraints.hpp"
#include "topology.hpp"

namespace acemd {

class GbForce;

struct Energies {
  double bond = 0, angle = 0, dihedral = 0, elec = 0, vdw = 0;
  double ureyBradley = 0, improper = 0, cmap = 0;  // CHARMM
  std::vector<double> external;  // per restraint
  double repulsion = 0;          // intermolecularRepulsion (all forces)
  double implicit = 0;           // generalized Born implicit solvent
  double external_total() const { double s = 0; for (double e : external) s += e; return s; }
  double potential() const {
    return bond + angle + dihedral + ureyBradley + improper + cmap + elec + vdw + external_total() + repulsion + implicit;
  }
};

class Simulation {
 public:
  explicit Simulation(const EngineInput& in);
  ~Simulation();
  Simulation(const Simulation&) = delete;
  Simulation& operator=(const Simulation&) = delete;
  void run();  // minimisation and MD as configured, with all outputs
  // State (after run(): the final state, as written to output.coor/.vel/.xsc)
  int natoms() const { return n_; }
  long step() const { return currentStep_; }
  std::vector<Vec3> positions() { return download_positions(true); }  // A, unwrapped
  std::vector<Vec3> velocities() { return download_velocities(); }    // A / AKMA time
  std::array<double, 3> box() const { return boxDims_; }               // reduced box: diagonal and tilt
  std::array<double, 3> box_tilt() const { return boxTilt_; }

 private:
  // With sum, the total force is written to force_; otherwise the integrator sums the pieces.
  // buildPairs: run the pair-list build (after forking PME and bonded, so they overlap a rebuild)
  void debug_check(long step, const char* what);
  ForceParts compute_forces(bool withEnergy, bool sum = true, bool buildPairs = false, int activeSchedule = 0);
  Energies download_energies();
  void wrap_coordinates();
  void minimize(long steps);
  double minimizer_energy();
  int line_search(double dis, double tol, long maxEval, double* a, double* u);
  void report_minimizer(long step, const Energies& e);
  // ACEMD 4 outputs: output.csv + console table, trajectories, restart.chk
  void report_acemd4(long step, const Energies& e, double ke);
  void write_trajectories(long step);
  void write_checkpoint(long step);
  void write_restart(long step);
  void check_constraints();
  std::vector<Vec3> download_positions(bool unwrapped = false);  // unwrapped: undo the periodic re-wrapping
  void launch_restraints(bool withEnergy, cudaStream_t s);
  // Box change (barostat): box-dependent state of the nonbonded, mesh and cell objects. Returns true when the
  // nonbonded object had to be rebuilt.
  bool set_box(const std::array<double, 3>& dims);  // triclinic: the tilt is scaled with the diagonal (isotropic)
  std::array<double, 3> boxTilt_{0, 0, 0};          // triclinic tilt (b.x, c.x, c.y) of the reduced box vectors
  // Monte Carlo barostat move (as OpenMM's MonteCarlo(Anisotropic/Membrane)Barostat); returns true if accepted
  bool barostat_move(long step, double energyOld);
  std::vector<Vec3> download_velocities();

  Config cfg_;
  Topology top_;
  std::array<double, 3> boxDims_{};
  Box box_;
  int n_;
  int dof_;
  cudaStream_t stream_ = nullptr;
  cudaStream_t pmeStream_ = nullptr;  // PME runs concurrently with bonded + nonbonded
  cudaEvent_t pmeFork_ = nullptr, pmeJoin_ = nullptr;
  cudaStream_t lateMeshStream_ = nullptr;
  cudaEvent_t gridZeroJoin_ = nullptr, lateMeshJoin_ = nullptr;
  cudaStream_t bondStream_ = nullptr;  // bonded terms, concurrent with the pair kernel
  cudaEvent_t bondFork_ = nullptr, bondJoin_ = nullptr, nbZeroJoin_ = nullptr;

  DeviceBuffer<float4> pos_, posOld_, vel_;
  DeviceBuffer<float4> force_;                       // total force
  DeviceBuffer<float3> forceNb_, forcePme_, forceDisp_;  // per group (ACEMD frc_total_nb / frc_pme); bonded in slots
  DeviceBuffer<float4> cgDir_, cgInit_;                   // conjugate-gradient work
  DeviceBuffer<double> reduce_;
  DeviceBuffer<double> energy_;
  DeviceBuffer<int> molRef_;  // per atom: reference atom of its molecule (for wrapping)

  std::unique_ptr<BondedForces> bonded_;
  std::unique_ptr<BondedForces> bondedFull_;  // ACEMD 4 minimisation: all bonds and angles (no constraints)
  std::unique_ptr<Nonbonded> nonbonded_;
  std::unique_ptr<Pme> pme_;
  std::unique_ptr<DispPme> disp_;      // LJ-PME reciprocal dispersion (ljpme on)
  cudaStream_t dispStream_ = nullptr;
  cudaEvent_t dispFork_ = nullptr, dispCellsReady_ = nullptr, dispJoin_ = nullptr;
  bool dispLaunched_ = false;
  double dispersionCoefficient_ = 0;  // long-range dispersion correction: energy = coefficient / volume
  bool smallBox_ = false;       // all-pairs direct space + B-spline Coulomb PME (in disp_)
  bool bmeshOpenmm_ = false;    // Coulomb mesh as OpenMM (small boxes, or pmemode openmm)
  double systemPmeTolerance_ = 5e-4, systemPmeAlpha_ = 0;  // OpenMM's PME settings (or those of an OpenMM system)
  std::array<int, 3> systemPmeGrid_{0, 0, 0};  // this step's dispersion mesh was started right after the drift
  void launch_dispersion(bool withEnergy, bool deferGather = false);
  EspSplit esp_;  // ESP split parameters (used when cfg_.esp)
  std::unique_ptr<Constraints> constraints_;
  std::unique_ptr<Integrator> integrator_;
  std::unique_ptr<TrajectoryWriter> traj_, trajVel_, trajForce_;
  std::unique_ptr<Restraints> restraints_;
  bool velocitiesFromTemperature_ = false;  // ACEMD 4: velocities drawn from a temperature (OpenMM half-step shift)
  bool nonperiodic_ = false;                       // OpenMM NoCutoff / CutoffNonPeriodic (implicit solvent, vacuum)
  static constexpr double kNonperiodicBox = 1.0e4;  // A: the frame of a non-periodic system
  std::unique_ptr<GbParams> gbParams_;
  std::unique_ptr<GbForce> gb_;
  struct Repulsion {
    DeviceBuffer<int> g1, g2;
    DeviceBuffer<unsigned char> member;  // bit 1: in group 1, bit 2: in group 2
    DeviceBuffer<int> body;              // per atom: molecule (pairs in one molecule do not interact)
    float sigma = 0, epsilon = 0;
  };
  std::vector<Repulsion> repulsions_;
  int nRestraints_ = 0, nRepulsions_ = 0;  // as in the input (energy columns)
  DeviceBuffer<float3> forceExt_;
  DeviceBuffer<int4> images_;   // periodic images removed by wrapping: unwrapped = pos + images * L
  NonbondedParams np_{};
  std::vector<int> rigidBody_;
  double espRc0_ = 0;                     // BCC direct-space support for the design box
  std::array<double, 3> designBox_{};
  // barostat
  int nMol_ = 0;
  DeviceBuffer<int> molIndex_;            // per atom: molecule
  DeviceBuffer<float> molInvCount_;       // per molecule: 1 / atoms
  DeviceBuffer<double> molSum_;           // per molecule: 3 coordinate sums
  DeviceBuffer<float4> baroPos_, baroForce_, baroPosLo_;
  DeviceBuffer<float4> posLo_;  // mixed precision: position low words (position = pos_ + posLo_)
  float4* pos_lo() { return cfg_.mixedPrecision ? posLo_.data() : nullptr; }
  DeviceBuffer<int> vsiteAtom_;      // virtual sites: atom, parents (-1: none), weights
  DeviceBuffer<int4> vsiteParent_;
  DeviceBuffer<float4> vsiteWeight_;
  void update_vsites(cudaStream_t s);
  double volumeScale_ = 0;
  long baroAttempts_ = 0, baroAccepted_ = 0, baroTotalAttempts_ = 0, baroTotalAccepted_ = 0;
  uint64_t baroRng_ = 0;
  long startStep_ = 0;          // step of restart.chk when continuing
  bool resumedFromCheckpoint_ = false;
  std::vector<int4> checkpointImages_;
  uint64_t seed_ = 0;
  double totalMass_ = 0;
  std::FILE* csv_ = nullptr;
  bool logHeaderDone_ = false;
  long currentStep_ = 0;
  std::string out(const std::string& path) const;  // output path in cfg_.outputDir
  double wallStart_ = 0, wallLast_ = 0;
  long stepStartTiming_ = 0, stepLast_ = 0;
};

}  // namespace acemd
