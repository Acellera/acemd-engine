#pragma once
#include <vector>

#include "cuda_util.cuh"
#include "prolate.hpp"

#ifndef ESP_DEG
#define ESP_DEG 7
#endif
namespace acemd {
constexpr int kEspSplitDegree = ESP_DEG;  // polynomial degree of the ESP split in the pair kernel
}
#include "topology.hpp"

namespace acemd {

// Optional third list travel class: LJ-inactive, rigid solvent O, all other LJ-active.
struct Role3List {
  unsigned oxygenRows;
  float3 squaredOffsets;
  unsigned halfProduct;  // rounded-up O and other magnitudes (two halves)
  float3 budget;         // guarded per-site radii; scalar path sums these exactly
  float2 support;        // Q/LJ
};

// All pointers are in original atom order and immutable during fixed-box NVT/NVE.
struct BccCorrectionCoeffs {
  float ec2, corrRc2, corrSw2, corrIds;
  int switching, swPoly;
  float espA[kEspSplitDegree+1], espDA[kEspSplitDegree];
};
struct BccCorrectionsView {
  const int *start, *end, *atom;
  const float4* param;
  BccCorrectionCoeffs coeff;
};

struct NonbondedParams {
  float cutoff;      // A
  float pairlist;    // A, >= cutoff (ACEMD "pairlistdist" / gridcellcutoff)
  bool switching;
  float switchdist;  // A
  float alpha;       // Ewald coefficient (1/A); 0 = plain truncated Coulomb (unless esp)
  bool openmmSwitch = false;  // OpenMM's LJ switch (polynomial in r) instead of ACEMD 2's CHARMM switch
  float minCellEdge = 0.f;   // optional lower bound; never overrides pair-list safety
  float corrCutoff = 0.f;    // 0 uses the normal cutoff and switch (legacy)
  float corrSwitchdist = 0.f;
  const EspSplit* esp = nullptr;  // ESP (prolate) split instead of the Gaussian Ewald split
  int sharedRamp = 0;  // 1: legacy fastmode ramp; 2: fitted C2 force switch
  float sharedAlpha = 0.f;
  double c2RampC0 = 0., c2RampC1 = 0.;
  float ljpmeBeta = 0.f;     // > 0: LJ-PME direct space (geometric dispersion correction; LJ not switched)
  float rfDielectric = 0.f;  // > 0 with alpha == 0: OpenMM's reaction field (CutoffPeriodic) instead of plain truncation
  bool splitCorrections = false;  // permit a sparse correction-list kernel on force-only steps
  bool allPairs = false;     // non-periodic system: all-pairs kernel regardless of the box
  bool modelRole3 = false;   // allow the geometric list-work model (constrained fixed-box MD, any time step and skin)
  bool allowBlackwellTensor = false;  // allow automatic tensor lists for the rigid-water role plan
};

// ACEMD 2's nonbonded method (force/gridcell, ntnbrlist, nonbonded_nt_*):
//
//  * Atoms are hashed into cells of edge >= pairlist/2 (capacity 64 atoms per cell).
//  * Each home cell owns a Neutral-Territory stencil of 17 cells: a z-tower of 5 cells
//    (2 below, home, 2 above) that supplies the i atoms, and the home cell plus a 12-cell
//    half plate in xy that supplies the j atoms.
//  * "bpairs": for each home cell, i atoms are grouped 8 at a time (an i-set); every j atom
//    within the pair-list distance of one of them gets a list entry with an 8-bit mask of
//    those i atoms (exclusions removed, each pair kept once). ACEMD used 32-atom i-sets; 8 wastes
//    fewer masked-out evaluations. Masks are pre-rotated by the entry's lane.
//  * The pair kernel runs one block per home cell: each lane holds j entries, each warp holds 4
//    copies of an i-set that rotates within 8-lane segments by shuffles. Forces on j accumulate in registers and are
//    staged in shared memory per block and added to the atoms' forces with global atomics (ACEMD
//    wrote per-stencil partial forces and summed them in a gather kernel; the atomics are faster).
//  * Pair interactions (LJ with CHARMM switch, erfc Coulomb) are evaluated directly; ACEMD's
//    4096-entry texture tables were measured slower on current GPUs.
//  * Excluded pairs (Ewald correction) and 1-4 pairs are per-atom lists.
// Cell positions are updated every step; the cells are rehashed and bpairs rebuilt when an
// atom has moved more than half the pair-list skin.
class Nonbonded {
 public:
  const std::vector<float>& c6_per_type() const { return c6type_; }
  static constexpr int kCellCap = 64;        // CELL_LIST_LEN
  static constexpr int kStencil = 17;        // CELL_NBRS_MAX
  static constexpr int kTower = 5;           // tower cells, slots 0..4
  static constexpr int kHomeSlot = 2;        // HOME_CELL_INDEX
  static constexpr int kIsets = 10;          // NT_PAIRSJ_NW
  static constexpr int kPairsPerIset = 13 * kCellCap;  // j candidates (home + plate) per i-set

  // rigidBody: per atom, the index of the rigid body (e.g. SETTLE water) it belongs to, or -1.
  // Corrections between atoms of one rigid body move nothing and are only evaluated for energies.
  Nonbonded(const Topology& top, const NonbondedParams& p, const Box& box, const std::vector<int>& rigidBody = {});
  ~Nonbonded();
  Nonbonded(const Nonbonded&) = delete;
  Nonbonded& operator=(const Nonbonded&) = delete;

  // Per step: update cell positions, and (if an atom moved more than half the skin,
  // or `force` is set) rehash the cells and rebuild bpairs. The decision is taken on the device:
  // nothing here synchronises with the host.
  // withPairs = false: the caller runs build_pairs() itself later (after forking other work that
  // only needs the cells, so it overlaps a rebuild).
  void update(const float4* pos, bool force, cudaStream_t s, bool withPairs = true, bool resetFlag = false, const float4* driftVel = nullptr, float dt = 0.f);
  // The split form permits a read-only consumer between displacement and rehash.
  // After displacement the decision is immutable until the next step. Only
  // when !*rebuild_flag() are the retained cell arrays valid at that point.
  void update_displacement(const float4* pos, bool force, cudaStream_t s, bool resetFlag);
  void update_order(const float4* pos, bool force, cudaStream_t s, bool withPairs, const float4* driftVel, float dt);
  int* rebuild_flag();
  // bpairs (returns at once on the device unless this step's update decided to rebuild)
  void build_pairs(cudaStream_t s);
  // Read back overflow flags and the rebuild count (synchronises `s`); throws on overflow.
  void check(cudaStream_t s);
  // Writes the direct-space force in physical-cell slot order as three SoA planes.
  // Between update() and the force sum, force_slots()[atom] maps original atom
  // indices back to discrete slots (negative for overflow, diagnosed by check()).
  int force_stride() const { return small_ ? n_ : nCells_ * kCellCap; }
  bool small() const { return small_; }
  // whether a box fits the cell grid (>= 5 cells per axis); otherwise the small-box all-pairs kernel is used
  static bool fits_cell_grid(const Box& box, float pairlist, float minCellEdge) {
    const float e = pairlist / 2 > minCellEdge ? pairlist / 2 : minCellEdge;
    return !box.tri && box.L.x < 5000.f && box.L.x / e >= 5.f && box.L.y / e >= 5.f && box.L.z / e >= 5.f;  // triclinic: all pairs
  }
  const int* force_slots() const { return cellSlot_.data(); }
  void compute(const float4* pos, float3* force, double* energy, bool withEnergy, cudaStream_t s, bool needsLists = false, bool bufferCleared = false,
               bool splitCorrections = false);
  // Force-only BCC optimization: evaluate sparse original-atom corrections off the pair CTA path.
  // Call after the cell order and force clear; accumulates into the same array as compute().
  bool has_split_corrections() const { return corrActive_.size() != 0; }
  void split_corrections(const float4* pos, float3* force, cudaStream_t s);
  const DeviceBuffer<int>& active_corrections() const { return corrActive_; }
  BccCorrectionsView sparse_correction_view() const {
    return {corrStart_.data(), corrRigid_.data(), corrAtom_.data(), corrParam_.data(), corrCoeff_};
  }
  long builds() const { return builds_; }
  // Barostat box change; false if the cell grid no longer fits (the caller rebuilds this object).
  bool set_box(const Box& box, const EspSplit* esp, cudaStream_t s);
  // The cell arrays (valid after update()), for kernels that want atoms in spatial order.
  CellView cells() const {
    return {nCells_ * kCellCap, kCellCap, ncell_, maxDisplacement_, cellCount_.data(), cellPos_.data(), cellAtom_.data()};
  }

 private:
  std::vector<float> c6type_;          // LJ-PME geometric coefficient per LJ type
  DeviceBuffer<float> c6atom_;         // ... per atom (prmtop order)
  void set_kernel_params(cudaStream_t stream = nullptr);
  void setup_geometry(bool useTensor);
  void check_status(cudaStream_t s);
  void print_stats(cudaStream_t s);

  int n_;
  bool small_ = false;
  bool initialWorkOrderReady_ = false;
  DeviceBuffer<int> cellOrder_;
  bool cellMorton_ = true;  // order atoms in a cell along a Morton curve (ACEMD_CELL_ORDER=index: by atom index)
  NonbondedParams p_;
  BccCorrectionCoeffs corrCoeff_{};
  Box box_;
  int nTypes_;
  float electroCut_ = 0.f;
  unsigned ljRows_ = ~0u;
  int roleSort_ = 0;
  bool shortCoulomb_ = false;
  bool c2VEval_ = false;  // certified v-basis C2 force; cached split-correction route only
  bool useTriangle_[2]{};  // separate and fused list phases
  int3 ncell_;
  int nCells_;
  long builds_ = 0;

  DeviceBuffer<float> charge_;     // q * sqrt(kCoulomb)
  DeviceBuffer<int> type_;
  DeviceBuffer<float2> ljTriangle_;  // symmetric force-only table
  DeviceBuffer<float2> lj_;        // (A, B) per type pair
  DeviceBuffer<int> exclStart_, excl_;  // CSR, sorted, all excluded partners (incl. 1-4)

  // Per-atom correction list (both directions): excluded pairs and 1-4 pairs
  DeviceBuffer<int> corrStart_, corrAtom_;
  DeviceBuffer<int> corrRigid_;     // per atom: start of its intra-rigid-body entries (energy only)
  DeviceBuffer<int> corrActive_;  // original atom indices with at least one non-rigid correction
  DeviceBuffer<float4> corrParam_;  // qq (scaled), 1/scee (0 for exclusions), A14, B14

  // Cells
  DeviceBuffer<int> cellCount_, cellAtom_, cellType_;
  float ahead_ = 3.f, anchorFrac_ = .8f;
  float maxDisplacement_{};        // bound for any atom, including mesh brick guards
  float3 listR2_{};                // inactive/inactive, mixed, active/active squared list limits
  bool roleTravel_ = false;
  bool modelRole3_ = false;   // the extended list policy does not change the Coulomb polynomial
  float3 roleSafe2_{}, roleClip_{}, roleAhead_{};
  Role3List role3_{};
  DeviceBuffer<float4> cellAnchor_;  // wrapped reference geometry, never used for forces
  DeviceBuffer<float4> cellPos_;    // wrapped position + charge
  DeviceBuffer<float4> atomShift_;  // wrap shift applied at hashing
  DeviceBuffer<float4> posRef_;     // reference xyz; w = role certificate squared (if enabled)
  DeviceBuffer<int> cellSlot_;      // per atom: index into the cell arrays (cell * 64 + slot), -1 if none
  DeviceBuffer<unsigned int> atomColumn_, columnFilter_, homeColumn_;
  DeviceBuffer<int> stencilCell_;   // [cell][17]
  DeviceBuffer<float4> stencilShift_, homeCenter_;

  // bpairs
  DeviceBuffer<unsigned int> bpairs_;  // [cell][8-atom i-set][832], packed rank/slot/stage/type/mask
  DeviceBuffer<unsigned int> coverPairs_;
  DeviceBuffer<int> coverSize_;
  DeviceBuffer<int> pairsSize_;     // [cell][iset]

  DeviceBuffer<int> hashCount_;  // zeroed after each reorder; only the next hash fills it
  DeviceBuffer<unsigned int> arrivalKeys_;  // temporary packed keys, for migrating atoms only
  int refillMode_ = 0;
  bool refillAudit_ = false;
  DeviceBuffer<int> status_;        // overflow flags, rebuild flag, rebuild count
};

}  // namespace acemd
