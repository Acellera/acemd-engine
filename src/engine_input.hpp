// The engine's input: named arrays handed over in memory by the Python layer (python/acemd_engine, through the C
// API in capi.cpp), which reads and parses every input file (ACEMD 4 input, force field, OpenMM System, coordinates,
// velocities, restart.chk, atom selections). The engine parses no input formats.
// Array types: 'f' float64, 'l' int64, 's' UTF-8 string; row-major.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "config.hpp"
#include "gb_params.hpp"
#include "io.hpp"
#include "topology.hpp"

namespace acemd {

// The OpenMM System, in engine units (A, kcal/mol, amu, e, radians)
struct OpenmmSystem {
  Topology top;                                   // masses as in the System (hydrogen mass repartitioning included)
  std::vector<std::array<double, 3>> constraints; // (i, j, distance A)
  bool removeCom = false;                         // CMMotionRemover
  int method = -1;                                // OpenMM NonbondedMethod (0 NoCutoff, 1 CutoffNonPeriodic, 2 CutoffPeriodic, 4 PME)
  double cutoff = 9.0, switchDistance = 0.0;      // A; switchDistance 0 = no switch
  double ewaldTolerance = 5e-4, alpha = 0.0;      // alpha (1/A), 0 = from the tolerance
  double rfDielectric = 78.3;                     // reaction-field dielectric (method 1, 2)
  std::array<int, 3> grid{0, 0, 0};
  bool barostat = false;                          // MonteCarlo(Anisotropic/Membrane)Barostat in the System
  double pressure = 1.0;
  int barostatKind = 0;                           // 0 isotropic, 1 anisotropic, 2 membrane (constant ratio)
  bool gb = false;                                // generalized Born implicit solvent
  GbParams gbp;
};

// A positional restraint with its selections resolved (ACEMD 4's acemd/restraints.py semantics)
struct RestraintSpec {
  std::string sel;                       // for the log
  std::vector<int> atoms;
  int mode[3] = {0, 0, 0};               // per axis: 0 off, 1 both sides (periodic), 2 +, 3 -
  int kind = 0;                          // centre: 0 each atom's reference position, 1 fixed point, 2 COM of a group
  std::vector<Vec3> ref;                 // kind 0: reference position of each restrained atom
  std::array<double, 3> point{0, 0, 0};  // kind 1
  std::vector<int> centerAtoms;          // kind 2
  std::vector<double> centerWeights;     // kind 2: masses
  std::array<double, 3> width{0, 0, 0};  // flat-bottom full width (A)
  std::array<double, 3> offset{0, 0, 0}; // added to the centre (kinds 1, 2)
  std::vector<std::pair<long, double>> setpoints;  // (step, k kcal/mol/A^2), increasing steps
};

// ACEMD 4's intermolecularRepulsion with its selections and molecules (bodies) resolved
struct RepulsionSpec {
  std::string sel, sel2;
  std::vector<int> g1, g2;
  std::vector<int> body;  // per atom (all atoms): molecule index; pairs in one molecule do not interact
  double sigma = 0, epsilon = 0;  // A, kcal/mol
};

// The state stored in restart.chk (read by the Python layer)
struct CheckpointState {
  long step = 0;
  uint64_t seed = 0;
  std::array<double, 3> box{0, 0, 0}, tilt{0, 0, 0};
  std::vector<Vec3> pos, vel;                  // wrapped positions (A), velocities (AKMA)
  std::vector<std::array<int, 4>> images;      // periodic images removed by wrapping
};

struct EngineInput {
  OpenmmSystem sys;
  Config cfg;
  std::vector<Vec3> positions;           // A
  std::vector<Vec3> velocities;          // AKMA (A / 48.888 fs); empty: from cfg.temperature
  std::array<double, 3> box{0, 0, 0};    // reduced box: diagonal and tilt (b.x, c.x, c.y)
  std::array<double, 3> boxTilt{0, 0, 0};
  std::vector<RestraintSpec> restraints;
  std::vector<RepulsionSpec> repulsions;
  bool hasCheckpoint = false;
  CheckpointState checkpoint;
};

struct ArrayRecord {
  char type = 0;                 // 'f', 'l', 's'
  std::vector<uint64_t> shape;
  std::vector<double> f;
  std::vector<int64_t> l;
  std::string s;
  size_t size() const { size_t n = 1; for (uint64_t d : shape) n *= d; return n; }
};
using ArrayMap = std::map<std::string, ArrayRecord>;

EngineInput build_engine_input(const ArrayMap& arrays);

}  // namespace acemd
