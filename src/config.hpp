// Run settings, filled from the engine input (engine_input.hpp) written by the Python layer.
#pragma once
#include <array>
#include <cstdint>
#include <string>

namespace acemd {

struct Config {
  // Dynamics
  double timestep = 4.0;          // fs
  long run = 0;                   // MD steps
  long minimize = 0;              // minimisation iterations (ACEMD 4: conjugate gradient, no constraints)
  double temperature = 298.15;    // initial velocities drawn at this temperature (K) when none are given; < 0: zero
  uint64_t seed = 0;              // 0: time-based
  bool langevin = false;          // thermostat (LangevinMiddle, as ACEMD 4)
  double langevintemp = 298.15;   // K
  double langevindamping = 1.0;   // 1/ps
  bool removeCom = false;         // centre-of-mass motion removed (OpenMM CMMotionRemover)

  // Barostat (Monte Carlo, every 25 steps)
  bool barostat = false;
  double barostatpressure = 1.0;  // bar
  bool barostatanisotropic = false, barostatconstratio = false, barostatconstxy = false;

  // Outputs (ACEMD 4): output.csv, trajectories and restart.chk every trajectoryperiod steps; output.coor/.vel/.xsc
  std::string trajectoryfile = "output.xtc";  // .xtc or .dcd
  std::string trajvelocityfile, trajforcefile;
  long trajectoryperiod = 25000;
  bool stepzero = false;
  std::string outputDir;          // relative output paths are taken in this directory (empty: current directory)

  // Precision and reproducibility
  bool mixedPrecision = true;     // float-float positions in the integrator and constraints
  bool deterministic = false;     // fixed-point force sums (bit-identical repeats and restarts)

  // fastmode: trade accuracy for speed (README): the LJ ramp, the BCC Coulomb cutoff chosen by a model force budget
  // with the composed near split, a 7.5 A Coulomb direct space on the prolate mesh. Off: the System's physics.
  bool fastmode = false;
  bool openmmswitch = false;      // LJ switch of switched Systems: false: ACEMD 2's (in r^2, as ants_swarm; the cheaper pair
                                  // kernel), true: OpenMM's (quintic in r, the System's own). Same switching range either way
  int compactlj = -1;             // ants_swarm's shared LJ ramp 7.46-8.20 A for 7.5-9 A switched Systems; -1: as fastmode
  // Nonbonded (cutoff, switch, PME/reaction field: from the System)
  double cutoff = 9.0;            // A
  bool switching = false;
  double switchdist = 7.5;
  double pairlistdist = -1.0;     // < 0: cutoff + 1.5
  bool pme = true;
  double rfDielectric = 0.0;      // no PME: reaction-field dielectric (0: plain cutoff Coulomb)
  int dispersionCorrection = -1;  // LJ long-range correction: -1 as the System, 0 off

  // Ewald mesh
  bool openmmPme = false;         // pmemode openmm: OpenMM's PME (Gaussian split, tolerance 5e-4, order 5)
  bool bccmesh = true;            // BCC two-coset mesh where the box allows it (else the prolate mesh)
  double bccratio = -1.0;         // BCC Coulomb cutoff / longest box edge (32^3 lattice); 0: by the fit's force budget only;
                                  // < 0 (default): by the force budget where its model applies (ants_swarm's default), else
                                  // 6.25 / 78.569 where that fits (passes the force test on tyk2, dhfr, bace)
  std::array<int, 3> pmegrid{0, 0, 0};
  double pmegridspacing = 1.0;
  double pmetolerance = 1e-6;
  // Ewald summation with prolates (ESP): prolate split + prolate spreading window on a coarse grid
  bool esp = true;
  double esptolerance = 3e-4;     // split: chi(1) (relative size of the split kernel at the cutoff)
  int espwindow = 5;              // spreading window points per dimension
  double espbandwidth = 11.5;     // window bandwidth c_w
  double espgridspacing = 2.5;    // A
  // LJ-PME (experimental): one cutoff for LJ and Coulomb, dispersion beyond it on a mesh
  bool ljpme = false;
  double ljpmetolerance = 5e-4;
  int ljpmeorder = 4;
  int ljpmegrid = 0;
};

}  // namespace acemd
