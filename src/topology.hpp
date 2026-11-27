// Host-side force-field description, in kcal/mol, Angstrom, amu, e (from the OpenMM System, see engine_input.hpp).
#pragma once
#include <array>
#include <utility>
#include <vector>

namespace acemd {

constexpr double kCoulomb = 332.0636;      // kcal mol^-1 A e^-2
constexpr double kBoltzmann = 0.001987191; // kcal mol^-1 K^-1
constexpr double kAkmaFs = 48.88821;       // 1 AKMA time unit in fs

struct Bond { int i, j; double k, r0; };                 // k (r - r0)^2
struct Angle { int i, j, k; double kt, t0; };            // kt (theta - t0)^2, radians
struct Dihedral { int i, j, k, l; double kp, phase; int n; };  // kp (1 + cos(n phi - phase))
struct Pair14 { int i, j; double scee, A14, B14; };      // 1-4 (OpenMM exception): Coulomb qq/scee, LJ A14/r^12 - B14/r^6
struct Improper { int i, j, k, l; double k0, psi0; };   // CHARMM: k0 (psi - psi0)^2, radians
struct CmapTerm { int a[8]; int map; };                  // CHARMM: two dihedrals (a0..a3, a4..a7), map index
struct CmapGrid { int n; std::vector<double> v; };       // n x n energies (kcal/mol), phi, psi from -180 step 360/n

// Massless virtual site at a fixed weighted average of 2 or 3 parent atoms (OpenMM Two/ThreeParticleAverageSite;
// e.g. the TIP4P charge site): x_site = sum w_i x_i, its force is spread to the parents with the same weights.
struct VirtualSite { int atom; int n; int p[3]; double w[3]; };

struct Topology {
  int natoms = 0;
  std::vector<VirtualSite> vsites;
  std::vector<std::pair<int, int>> constrainedPairs;  // OpenMM System constraints (their bonds may be absent)
  std::vector<double> charge;   // e
  std::vector<double> mass;     // amu
  std::vector<int> ljType;      // 0-based
  int nLjTypes = 0;
  std::vector<double> ljA, ljB; // nLjTypes^2, E = A/r^12 - B/r^6

  std::vector<Bond> bonds;
  std::vector<Angle> angles;
  std::vector<Dihedral> dihedrals;
  std::vector<Pair14> pairs14;
  bool charmm = false;                          // CHARMM terms present (Urey-Bradley, impropers, CMAP, NBFIX table)
  int dispersionCorrection = 0;                 // LJ long-range correction in the System: 1 on, 0 off
  std::vector<Bond> ureyBradley;                // k (r13 - s0)^2
  std::vector<Improper> impropers;
  std::vector<CmapTerm> cmaps;
  std::vector<CmapGrid> cmapGrids;
  std::vector<std::vector<int>> exclusions;  // per atom, all excluded partners (both directions)
};

}  // namespace acemd
