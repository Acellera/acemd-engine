#include "simulation.hpp"
#include "bcc_design.hpp"
#include "compact_lj.hpp"
#include "compact_lj_c2.hpp"
#include "gb.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <ctime>
#include <fstream>
#include <sys/stat.h>

namespace acemd {
namespace {

constexpr int kThreads = 256;
constexpr long kCoordWrapFreq = 10000;  // as ACEMD 2: re-wrap coordinates and rehash
constexpr long kBarostatFreq = 25;      // Monte Carlo barostat attempts (OpenMM's default frequency)
constexpr double kBccMinRatio = 2.42 / 32;  // BCC by force budget: Coulomb cutoff / longest edge where the search starts
constexpr double kBccFixedRatio = 6.25 / 78.569;  // LJ-PME's BCC cutoff / longest edge; also bounds the fallback's domain
// BCC outside the budget model: Coulomb cutoff / longest edge (2.24 grid spacings). On ApoA1 (108.9 A) 0.070 gives a
// force error of 2.5e-4 (OpenMM's default PME 4.5e-4) and 3.8 % more speed than 0.0795 (1.1e-4); 26 Nov 2026
constexpr double kBccFallbackRatio = 0.070;
// Experiments on the mesh selection (no effect when unset): ACEMD_BCC_HMAX and ACEMD_BCC_MINRATIO move the upper grid
// spacing of the force-budget model's domain and the ratio where its search starts; ACEMD_ESP_GRIDSPACING and
// ACEMD_ESP_TOLERANCE set the prolate mesh's spacing and split tolerance (with ACEMD_ELECTRO_CUTOFF, its direct space).
double env_num(const char* name, double fallback) {
  const char* v = std::getenv(name);
  return v && *v ? std::stod(v) : fallback;
}
// Minimiser line search: largest atom displacement along a direction (A), interval tolerance, evaluation limit
constexpr double kMinDisplacement = 1.0, kMinTolerance = 1e-2;
constexpr long kMinMaxEvaluations = 1000000000;

// Predict work in equivalent list-pair slots. For a homogeneous mixture the
// expected number of neighbors of each kind is proportional to its sphere's
// volume; only pairs with a nonzero LJ table entry need the larger sphere.
// The pair and PME streams overlap. The extra fraction of direct work accounts
// for the rebuilt-list steps, which cannot overlap all their list construction.
// Reciprocal work has a per-particle term (two 4^3 assignments + contractions)
// and a mesh term (full complex forward/filter/reverse on N^3). Coarse weights
// approximate the instruction cost of those kernels; this isn't a timing fit
// or a physics criterion. Require a clear predicted improvement before changing
// the lattice, which also avoids a larger grid on reciprocal-limited boxes.
double bcc_work(const EspSplit& split, int n, double volume, double ljPairFraction, double ljCut, double skin,
                bool composedNear) {
  const auto cube=[](double r){return r*r*r;};
  const double pairs = 2.09439510239319549 * n * double(n) / volume;
  const double qWeight = composedNear ? 1. : 1.2; // seventh-degree near polynomial vs. composed cubic
  const double ljWeight = 1.2;
  const double direct = pairs*((1-ljPairFraction)*cube(split.rc+skin)*qWeight +
                                ljPairFraction*cube(ljCut+skin)*ljWeight);
  const double N=split.bccN;
  const double mesh=90.*n + 6.*cube(N)*std::log2(N)/5.;
  return std::max(direct,mesh) + .12*direct;
}

double bcc_lj_pair_fraction(const Topology& top) {
  const int types=top.nLjTypes;
  std::vector<double> rho(types);
  for (int t : top.ljType) ++rho[t];
  for (double& v : rho) v /= top.natoms;
  double active=0;
  for (int i=0; i<types; ++i) for (int j=0; j<types; ++j) {
    const int k=i*types+j;
    if (top.ljA[k]!=0 || top.ljB[k]!=0) active += rho[i]*rho[j];
  }
  return std::min(1.,active);
}

// Shift every molecule into the primary box, by the image of its reference atom.
__global__ void molecule_shift_kernel(int n, const float4* __restrict__ pos, const int* __restrict__ ref, Box box,
                                      float4* shift) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 r = pos[ref[i]];
  if (box.tri) {  // into the reduced cell: c, then b, then a
    const float nz = floorf(r.z * box.invL.z);
    const float ny = floorf((r.y - nz * box.tilt.z) * box.invL.y);
    const float nx = floorf((r.x - nz * box.tilt.y - ny * box.tilt.x) * box.invL.x);
    shift[i] = make_float4(-(nx * box.L.x + ny * box.tilt.x + nz * box.tilt.y), -(ny * box.L.y + nz * box.tilt.z),
                           -nz * box.L.z, 0.0f);
    return;
  }
  shift[i] = make_float4(-box.L.x * floorf(r.x * box.invL.x), -box.L.y * floorf(r.y * box.invL.y),
                         -box.L.z * floorf(r.z * box.invL.z), 0.0f);
}
__global__ void apply_shift_kernel(int n, float4* pos, float4* posLo, const float4* __restrict__ shift, int4* images,
                                   Box box) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 p = pos[i], s = shift[i];
  if (posLo) { float4 l = posLo[i]; ff_add3(p, l, s.x, s.y, s.z); posLo[i] = l; pos[i] = p; }
  else pos[i] = make_float4(p.x + s.x, p.y + s.y, p.z + s.z, p.w);
  int4 m = images[i];
  // the shift in box vectors (exact for orthorhombic boxes, where the tilt is zero)
  const int kz = (int)rintf(s.z * box.invL.z);
  const int ky = (int)rintf((s.y - kz * box.tilt.z) * box.invL.y);
  const int kx = (int)rintf((s.x - ky * box.tilt.x - kz * box.tilt.y) * box.invL.x);
  images[i] = make_int4(m.x - kx, m.y - ky, m.z - kz, 0);
}

// Barostat: geometric centre of each molecule (as OpenMM), then scale the centres
__global__ void mol_sum_kernel(int n, const float4* __restrict__ pos, const float4* __restrict__ posLo,
                               const int* __restrict__ mol, double* sum) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 p = pos[i];
  const float4 l = posLo ? posLo[i] : make_float4(0.f, 0.f, 0.f, 0.f);
  const int m = mol[i];
  atomicAdd(sum + 3 * m, (double)p.x + l.x);
  atomicAdd(sum + 3 * m + 1, (double)p.y + l.y);
  atomicAdd(sum + 3 * m + 2, (double)p.z + l.z);
}
__global__ void mol_scale_kernel(int n, float4* pos, float4* posLo, const int* __restrict__ mol,
                                 const double* __restrict__ sum, const float* __restrict__ invCount, float3 f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int m = mol[i];
  const float c = invCount[m];
  float4 p = pos[i];
  const float dx = (f.x - 1.0f) * (float)sum[3 * m] * c, dy = (f.y - 1.0f) * (float)sum[3 * m + 1] * c,
              dz = (f.z - 1.0f) * (float)sum[3 * m + 2] * c;
  if (posLo) { float4 l = posLo[i]; ff_add3(p, l, dx, dy, dz); posLo[i] = l; }
  else { p.x += dx; p.y += dy; p.z += dz; }
  pos[i] = p;
}

// Virtual sites (massless): x_site = sum_k w_k x_parent_k; the site's force goes to the parents with the same weights.
__global__ void vsite_positions_kernel(int n, const int* __restrict__ site, const int4* __restrict__ par,
                                       const float4* __restrict__ w, float4* pos, float4* posLo) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int4 p = par[i];
  const float4 wt = w[i];
  const float4 a = pos[p.x], b = pos[p.y];
  float x = wt.x * a.x + wt.y * b.x, y = wt.x * a.y + wt.y * b.y, z = wt.x * a.z + wt.y * b.z;
  if (p.z >= 0) { const float4 c = pos[p.z]; x += wt.z * c.x; y += wt.z * c.y; z += wt.z * c.z; }
  const int s = site[i];
  pos[s] = make_float4(x, y, z, pos[s].w);
  if (posLo) posLo[s] = make_float4(0.f, 0.f, 0.f, 0.f);
}
__global__ void vsite_forces_kernel(int n, const int* __restrict__ site, const int4* __restrict__ par,
                                    const float4* __restrict__ w, ForceParts fp, float* ext, int natoms) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int s = site[i];
  // the site's total force from its pieces (the external piece included: restraints, implicit solvent; the spread
  // below only ever writes to parents, never to sites)
  float4* total = fp.total;
  const float4 keep = total[s];
  const float3 f = sum_force(fp, s);
  total[s] = keep;
  const int4 p = par[i];
  const float4 wt = w[i];
  const int pk[3] = {p.x, p.y, p.z};
  const float wk[3] = {wt.x, wt.y, wt.z};
  for (int k = 0; k < 3; ++k) {
    if (pk[k] < 0) continue;
    atomicAdd(ext + pk[k], wk[k] * f.x);
    atomicAdd(ext + natoms + pk[k], wk[k] * f.y);
    atomicAdd(ext + 2 * natoms + pk[k], wk[k] * f.z);
  }
}
__global__ void vsite_zero_total_kernel(int n, const int* __restrict__ site, float4* total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) total[site[i]] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// ACEMD 4's intermolecularRepulsion: WCA between atoms of different molecules (bodies) in group 1 x group 2.
// One thread per group-1 atom; a pair inside both groups is counted once.
__global__ void repulsion_kernel(int n1, const int* __restrict__ g1, int n2, const int* __restrict__ g2,
                                 const unsigned char* __restrict__ member, const int* __restrict__ body,
                                 const float4* __restrict__ pos, Box box, float sigma2, float eps, float rc2,
                                 float* force, int n, double* energy, bool withEnergy) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n1) return;
  const int a = g1[t];
  const float4 pa = pos[a];
  float fx = 0, fy = 0, fz = 0, e = 0;
  for (int k = 0; k < n2; ++k) {
    const int b = g2[k];
    if (b == a || body[b] == body[a]) continue;
    if ((member[b] & 1) && (member[a] & 2) && b < a) continue;  // counted from b's side
    const float3 d = min_image(sub(pos[b], pa), box);
    const float r2 = dot(d, d);
    if (r2 >= rc2) continue;
    const float sr2 = sigma2 / r2, sr6 = sr2 * sr2 * sr2;
    const float dw = 4.f * eps * (6.f * sr6 - 12.f * sr6 * sr6) / r2;  // (dE/dr)/r
    fx += dw * d.x; fy += dw * d.y; fz += dw * d.z;
    atomicAdd(force + b, -dw * d.x);
    atomicAdd(force + n + b, -dw * d.y);
    atomicAdd(force + 2 * n + b, -dw * d.z);
    if (withEnergy) e += 4.f * eps * (sr6 * sr6 - sr6) + eps;
  }
  atomicAdd(force + a, fx);
  atomicAdd(force + n + a, fy);
  atomicAdd(force + 2 * n + a, fz);
  if (withEnergy && e != 0.f) atomicAdd(energy, (double)e);
}

// OpenMM's setVelocitiesToTemperature for a leapfrog integrator (LangevinMiddle): the generated on-step velocities
// become half-step ones, v(-dt/2) = v(0) - dt/2 F/m.
__global__ void half_step_back_kernel(int n, float4* vel, const float4* __restrict__ f, float halfDt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 v = vel[i];
  const float4 F = f[i];
  const float k = halfDt * v.w;
  v.x -= k * F.x; v.y -= k * F.y; v.z -= k * F.z;
  vel[i] = v;
}

// Conjugate-gradient vector operations (cgmin.cpp, on the device)
__global__ void cg_set_pos_kernel(int n, float4* pos, const float4* __restrict__ init, const float4* __restrict__ dir,
                                  float a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 p = init[i], d = dir[i];
  pos[i] = make_float4(p.x + a * d.x, p.y + a * d.y, p.z + a * d.z, p.w);
}
__global__ void cg_new_dir_kernel(int n, float4* dir, const float4* __restrict__ f, float beta) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 d = dir[i], g = f[i];
  dir[i] = make_float4(g.x + beta * d.x, g.y + beta * d.y, g.z + beta * d.z, 0.0f);
}
// out[0] += sum |v|^2 ; out[1] = max |v|^2
__global__ void cg_norms_kernel(int n, const float4* __restrict__ v, double* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  double s = 0.0, m = 0.0;
  if (i < n) {
    float4 x = v[i];
    s = (double)x.x * x.x + (double)x.y * x.y + (double)x.z * x.z;
    m = s;
  }
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_down_sync(0xffffffffu, s, o);
    m = fmax(m, __shfl_down_sync(0xffffffffu, m, o));
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(out, s);
    unsigned long long* mb = reinterpret_cast<unsigned long long*>(out + 1);
    atomicMax(mb, (unsigned long long)__double_as_longlong(m));  // m >= 0: integer order == double order
  }
}

// Make every molecule whole: walk the bond graph and place each atom at the minimum image of its
// bonded neighbour (inputs may have been wrapped per atom).
int make_molecules_whole(const Topology& top, std::vector<Vec3>& pos, const std::array<double, 3>& L,
                         const std::array<double, 3>& tilt) {
  std::vector<std::vector<int>> adj(top.natoms);
  for (auto& b : top.bonds) { adj[b.i].push_back(b.j); adj[b.j].push_back(b.i); }
  std::vector<char> seen(top.natoms, 0);
  std::vector<int> stack;
  int moved = 0;
  for (int root = 0; root < top.natoms; ++root) {
    if (seen[root]) continue;
    seen[root] = 1;
    stack.push_back(root);
    while (!stack.empty()) {
      int a = stack.back();
      stack.pop_back();
      for (int b : adj[a]) {
        if (seen[b]) continue;
        seen[b] = 1;
        double d[3] = {pos[b][0] - pos[a][0], pos[b][1] - pos[a][1], pos[b][2] - pos[a][2]};
        const double vec[3][3] = {{L[0], 0, 0}, {tilt[0], L[1], 0}, {tilt[1], tilt[2], L[2]}};
        for (int k = 2; k >= 0; --k) {  // c, b, a (orthorhombic: per axis)
          const double s = std::nearbyint(d[k] / L[k]);
          if (s == 0.0) continue;
          for (int j = 0; j < 3; ++j) { d[j] -= s * vec[k][j]; pos[b][j] -= s * vec[k][j]; }
          ++moved;
        }
        stack.push_back(b);
      }
    }
  }
  return moved;
}

// Merge LJ types whose interactions with every used type are identical (CHARMM gives many atom types the same LJ
// parameters) and drop unused types: the pair kernels' fast paths need at most 32 types. Energies are unchanged.
int compact_lj_types(Topology& t) {
  const int n = t.nLjTypes;
  if (n <= 1) return n;
  std::vector<char> used(n, 0);
  for (int a : t.ljType) used[a] = 1;
  std::vector<int> map(n, -1), reps;
  for (int i = 0; i < n; ++i) {
    if (!used[i]) continue;
    for (int r : reps) {
      bool same = true;
      for (int j = 0; j < n && same; ++j)
        same = !used[j] || (t.ljA[(size_t)i * n + j] == t.ljA[(size_t)r * n + j] && t.ljB[(size_t)i * n + j] == t.ljB[(size_t)r * n + j]);
      if (same) { map[i] = map[r]; break; }
    }
    if (map[i] < 0) { map[i] = (int)reps.size(); reps.push_back(i); }
  }
  const int m = (int)reps.size();
  if (m == n) return n;
  std::vector<double> A((size_t)m * m), B((size_t)m * m);
  for (int x = 0; x < m; ++x)
    for (int y = 0; y < m; ++y) {
      A[(size_t)x * m + y] = t.ljA[(size_t)reps[x] * n + reps[y]];
      B[(size_t)x * m + y] = t.ljB[(size_t)reps[x] * n + reps[y]];
    }
  for (int& ty : t.ljType) ty = map[ty];
  t.ljA.swap(A);
  t.ljB.swap(B);
  t.nLjTypes = m;
  return m;
}

bool file_exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

// ACEMD 4 keeps the previous outputs of a run without `restart`: output.csv -> output.1.csv (output.2.csv, ...)
void backup_file(const std::string& p) {
  if (!file_exists(p)) return;
  const size_t dot = p.find_last_of('.');
  const std::string stem = dot == std::string::npos ? p : p.substr(0, dot), ext = dot == std::string::npos ? "" : p.substr(dot);
  std::string dst;
  for (int k = 1;; ++k)
    if (!file_exists(dst = stem + "." + std::to_string(k) + ext)) break;
  if (std::rename(p.c_str(), dst.c_str()) == 0) log_printf("# Backed up '%s' to '%s'\n", p.c_str(), dst.c_str());
}

double wall_seconds() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::vector<int> molecule_reference_atoms(const Topology& top) {
  std::vector<int> parent(top.natoms);
  std::iota(parent.begin(), parent.end(), 0);
  std::function<int(int)> find = [&](int a) { return parent[a] == a ? a : parent[a] = find(parent[a]); };
  for (auto& b : top.bonds) {
    int x = find(b.i), y = find(b.j);
    if (x != y) parent[std::max(x, y)] = std::min(x, y);
  }
  for (auto& c : top.constrainedPairs) {  // an OpenMM System drops constrained bonds (rigid water has none)
    int x = find(c.first), y = find(c.second);
    if (x != y) parent[std::max(x, y)] = std::min(x, y);
  }
  for (auto& v : top.vsites) {  // a virtual site moves with its parents' molecule
    int x = find(v.atom), y = find(v.p[0]);
    if (x != y) parent[std::max(x, y)] = std::min(x, y);
  }
  std::vector<int> ref(top.natoms);
  for (int a = 0; a < top.natoms; ++a) ref[a] = find(a);
  return ref;
}

}  // namespace

Simulation::Simulation(const EngineInput& in) : cfg_(in.cfg) {
  if (cfg_.compactlj < 0) cfg_.compactlj = cfg_.fastmode;
  // The defaults are ants_swarm's: BCC Coulomb cutoff by the force budget with the composed near split, ACEMD 2's LJ
  // switch (with a model-screened C2 variant for ordinary LJ), no fastmode ramp (bccratio < 0: the budget
  // where its model applies, else the fixed ratio, see setup below)
  log_printf("# Mode: LJ ramp %s, LJ switch %s, BCC Coulomb cutoff %s\n", cfg_.compactlj ? "on (fastmode)" : "off",
             cfg_.openmmswitch ? "OpenMM's" : "ACEMD 2's",
             cfg_.bccratio > 0 ? "fixed (bcc_ratio)" : cfg_.bccratio == 0 ? "by force budget" : "automatic");
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  int lowPrio, highPrio;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowPrio, &highPrio));
  CUDA_CHECK(cudaStreamCreateWithPriority(&pmeStream_, cudaStreamNonBlocking, highPrio));
  CUDA_CHECK(cudaEventCreateWithFlags(&pmeFork_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&pmeJoin_, cudaEventDisableTiming));
  CUDA_CHECK(cudaStreamCreateWithFlags(&bondStream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&bondFork_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&bondJoin_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&nbZeroJoin_, cudaEventDisableTiming));
  const OpenmmSystem& sys = in.sys;
  top_ = sys.top;
  n_ = top_.natoms;
  nRestraints_ = (int)in.restraints.size();
  nRepulsions_ = (int)in.repulsions.size();
  log_printf("# System: %d particles, %zu constraints, %zu bonds, %zu angles, %zu torsions, %zu impropers, %zu CMAP, "
              "%d LJ types, %zu 1-4 pairs\n",
              n_, sys.constraints.size(), top_.bonds.size(), top_.angles.size(), top_.dihedrals.size(),
              top_.impropers.size(), top_.cmaps.size(), top_.nLjTypes, top_.pairs14.size());
  if (sys.method < 0 || sys.method > 4 || sys.method == 3)
    fail("NonbondedForce method %d is not supported (NoCutoff, CutoffNonPeriodic, CutoffPeriodic, PME)", sys.method);
  cfg_.pme = sys.method == 4;
  cfg_.rfDielectric = sys.rfDielectric;
  cfg_.cutoff = sys.cutoff;
  // Non-periodic (implicit solvent, vacuum): a box far larger than the system with all-pair interactions, no
  // wrapping, no long-range correction; NoCutoff takes every pair (plain Coulomb, no reaction field)
  nonperiodic_ = sys.method <= 1;
  if (nonperiodic_) {
    if (sys.method == 0) { cfg_.cutoff = 0.4 * kNonperiodicBox; cfg_.rfDielectric = 0.0; }
    top_.dispersionCorrection = 0;
  }
  if (sys.gb) gbParams_ = std::make_unique<GbParams>(sys.gbp);
  cfg_.switching = sys.switchDistance > 0;
  if (cfg_.switching) cfg_.switchdist = sys.switchDistance;
  if (cfg_.pairlistdist < 0) cfg_.pairlistdist = cfg_.cutoff + 1.5;
  cfg_.removeCom = sys.removeCom;
  systemPmeTolerance_ = sys.ewaldTolerance;
  systemPmeAlpha_ = sys.alpha;
  systemPmeGrid_ = sys.grid;
  if (sys.barostat && !cfg_.barostat) {
    if (!cfg_.langevin) fail("the System has a barostat: the thermostat must be on");
    cfg_.barostat = true;
    cfg_.barostatpressure = sys.pressure;
    cfg_.barostatanisotropic = sys.barostatKind == 1;
    cfg_.barostatconstratio = sys.barostatKind == 2;
    log_printf("# Barostat from the System: %.5g bar\n", sys.pressure);
  }
  // The BCC mesh is exact under isotropic box scaling only; anisotropic moves use the prolate mesh
  if (cfg_.barostat && (cfg_.barostatanisotropic || cfg_.barostatconstratio || cfg_.barostatconstxy)) cfg_.bccmesh = false;

  // Coordinates, velocities and box (or the state of restart.chk)
  std::vector<Vec3> pos = in.positions, v0 = in.velocities;
  if (nonperiodic_) { boxDims_ = {kNonperiodicBox, kNonperiodicBox, kNonperiodicBox}; boxTilt_ = {0, 0, 0}; }
  else { boxDims_ = in.box; boxTilt_ = in.boxTilt; }
  if (!(boxDims_[0] > 0 && boxDims_[1] > 0 && boxDims_[2] > 0)) fail("no periodic box");
  const bool fromCheckpoint = in.hasCheckpoint;
  if (fromCheckpoint) {
    const CheckpointState& c = in.checkpoint;
    resumedFromCheckpoint_ = true;
    startStep_ = c.step;
    seed_ = c.seed;
    boxDims_ = c.box;
    boxTilt_ = c.tilt;
    pos = c.pos;
    v0 = c.vel;
    checkpointImages_.resize(n_);
    for (int a = 0; a < n_; ++a) checkpointImages_[a] = make_int4(c.images[a][0], c.images[a][1], c.images[a][2], c.images[a][3]);
    cfg_.minimize = 0;  // as ACEMD 4: no minimisation when continuing
    log_printf("# Continuing from restart.chk at step %ld\n", startStep_);
  }
  box_ = make_box(boxDims_, boxTilt_);
  if (box_.tri)
    log_printf("# Box (triclinic, reduced): a = (%.4f, 0, 0) b = (%.4f, %.4f, 0) c = (%.4f, %.4f, %.4f) A\n", boxDims_[0],
                boxTilt_[0], boxDims_[1], boxTilt_[1], boxTilt_[2], boxDims_[2]);
  else log_printf("# Box: %.4f x %.4f x %.4f A\n", boxDims_[0], boxDims_[1], boxDims_[2]);
  if (int moved = fromCheckpoint ? 0 : make_molecules_whole(top_, pos, boxDims_, boxTilt_))
    log_printf("# Made molecules whole across the periodic boundary (%d coordinate shifts)\n", moved);
  const std::vector<double>& mass = top_.mass;
  totalMass_ = std::accumulate(top_.mass.begin(), top_.mass.end(), 0.0);

  // Long-range dispersion correction (OpenMM's NonbondedForce formula, per pair of LJ types, including the part of
  // the switching region removed by the switch): E = 8 pi N^2 [<A/4>/(9 rc^9) - <B/4>/(3 rc^3) + <I_sw>] / V.
  // As the System's NonbondedForce (or the NBFIX table force); TEST_DISABLE_DISPERSION_CORRECTION turns it off.
  {
    {
      const int before = top_.nLjTypes;
      if (compact_lj_types(top_) != before)
        log_printf("# LJ types: %d distinct of %d\n", top_.nLjTypes, before);
    }
    int on = cfg_.dispersionCorrection < 0 ? top_.dispersionCorrection : cfg_.dispersionCorrection;
    if (std::getenv("TEST_DISABLE_DISPERSION_CORRECTION")) on = 0;  // ACEMD 4's test switch
    if (on && !cfg_.ljpme) {
      const int nt = top_.nLjTypes;
      std::vector<double> cnt(nt, 0.0);
      for (int a = 0; a < n_; ++a) cnt[top_.ljType[a]] += 1.0;
      const double rc = cfg_.cutoff, rs = cfg_.switchdist;
      auto sw_integral = [&](double A, double B) {  // int_rs^rc r^2 (A/4 r^-12 - B/4 r^-6) (1 - S(r)) dr, Simpson
        const int m = 2000;
        const double h = (rc - rs) / m;
        double sum = 0;
        for (int k = 0; k <= m; ++k) {
          const double r = rs + k * h, x = (r - rs) / (rc - rs);
          const double S = 1 - 10 * x * x * x + 15 * x * x * x * x - 6 * x * x * x * x * x;
          const double f = r * r * (0.25 * A * std::pow(r, -12) - 0.25 * B * std::pow(r, -6)) * (1 - S);
          sum += f * (k == 0 || k == m ? 1 : (k % 2 ? 4 : 2));
        }
        return sum * h / 3;
      };
      double s1 = 0, s2 = 0, s3 = 0;
      for (int i = 0; i < nt; ++i)
        for (int j = i; j < nt; ++j) {
          const double c = i == j ? cnt[i] * (cnt[i] + 1) / 2 : cnt[i] * cnt[j];
          if (c == 0) continue;
          const double A = top_.ljA[(size_t)i * nt + j], B = top_.ljB[(size_t)i * nt + j];
          s1 += c * 0.25 * A;
          s2 += c * 0.25 * B;
          if (cfg_.switching) s3 += c * sw_integral(A, B);
        }
      const double npairs = (double)n_ * (n_ + 1) / 2;
      dispersionCoefficient_ = 8 * M_PI * (double)n_ * n_ *
                               (s1 / npairs / (9 * std::pow(rc, 9)) - s2 / npairs / (3 * std::pow(rc, 3)) + s3 / npairs);
      log_printf("# Long-range dispersion correction: %.3f kcal/mol at the initial volume\n",
                  dispersionCoefficient_ / (boxDims_[0] * boxDims_[1] * boxDims_[2]));
    }
  }

  // Constraints; drop the bonded terms they make redundant
  const double dtAkma = cfg_.timestep / kAkmaFs;
  if (const char* dump = std::getenv("ACEMD_DUMP_TOPOLOGY")) {  // debug: nonbonded parameters as JSON
    std::FILE* f = std::fopen(dump, "w");
    std::fprintf(f, "{\"charge\":[");
    for (int a = 0; a < top_.natoms; ++a) std::fprintf(f, "%s%.8g", a ? "," : "", top_.charge[a]);
    std::fprintf(f, "],\"type\":[");
    for (int a = 0; a < top_.natoms; ++a) std::fprintf(f, "%s%d", a ? "," : "", top_.ljType[a]);
    std::fprintf(f, "],\"ntypes\":%d,\"A\":[", top_.nLjTypes);
    for (size_t k = 0; k < top_.ljA.size(); ++k) std::fprintf(f, "%s%.10g", k ? "," : "", top_.ljA[k]);
    std::fprintf(f, "],\"B\":[");
    for (size_t k = 0; k < top_.ljB.size(); ++k) std::fprintf(f, "%s%.10g", k ? "," : "", top_.ljB[k]);
    std::fprintf(f, "],\"p14\":[");
    for (size_t k = 0; k < top_.pairs14.size(); ++k) {
      const auto& q = top_.pairs14[k];
      std::fprintf(f, "%s[%d,%d,%.8g,%.10g,%.10g]", k ? "," : "", q.i, q.j, q.scee, q.A14, q.B14);
    }
    std::fprintf(f, "],\"nexcl\":%zu}\n", [&] { size_t c = 0; for (auto& e : top_.exclusions) c += e.size(); return c; }());
    std::fclose(f);
  }
  ConstraintSetup cs = setup_constraints_explicit(top_, sys.constraints);
  std::vector<Bond> bonds;
  std::vector<Angle> angles;
  for (size_t b = 0; b < top_.bonds.size(); ++b) if (!cs.bondConstrained[b]) bonds.push_back(top_.bonds[b]);
  for (size_t a = 0; a < top_.angles.size(); ++a) if (!cs.angleRigid[a]) angles.push_back(top_.angles[a]);
  bonded_ = std::make_unique<BondedForces>(n_, bonds, angles, top_.dihedrals);
  if (top_.charmm) bonded_->set_charmm(top_);
  // ACEMD 4 minimises without constraints and with every bonded term (constrained bonds included)
  if (!cs.clusters.empty() && cfg_.minimize > 0)
    bondedFull_ = std::make_unique<BondedForces>(n_, top_.bonds, top_.angles, top_.dihedrals);
  if (bondedFull_ && top_.charmm) bondedFull_->set_charmm(top_);
  if (!cs.clusters.empty()) constraints_ = std::make_unique<Constraints>(cs.clusters, dtAkma, n_);
  dof_ = 3 * (n_ - (int)top_.vsites.size()) - cs.nConstraints - (cfg_.removeCom ? 3 : 0);
  log_printf("# There are %d degrees of freedom\n", dof_);

  // Device state
  std::vector<float4> hp(n_), hv(n_);
  std::vector<char> isSite(n_, 0);
  for (auto& v : top_.vsites) isSite[v.atom] = 1;
  for (int a = 0; a < n_; ++a)
    if (!(mass[a] > 0.0) && !isSite[a]) fail("atom %d has zero mass and is not a virtual site", a);
  // Input velocities (a file, or restart.chk) take precedence over the temperature
  const bool randomVelocities = v0.empty() && cfg_.temperature > 0;
  velocitiesFromTemperature_ = v0.empty() && cfg_.temperature >= 0;
  if (v0.empty()) {
    v0.assign(n_, {0, 0, 0});
    if (randomVelocities) {  // deven/setvelocity.cpp: Gaussian per component, sqrt(kT/m)
      std::mt19937_64 rng(cfg_.seed ? cfg_.seed : 12345);
      std::normal_distribution<double> nd;
      for (int a = 0; a < n_; ++a)
        for (int d = 0; d < 3; ++d) v0[a][d] = nd(rng) * std::sqrt(kBoltzmann * cfg_.temperature / mass[a]);
    }
  }
  std::vector<float4> hlo(n_, make_float4(0.f, 0.f, 0.f, 0.f));
  for (int a = 0; a < n_; ++a) {
    hp[a] = make_float4((float)pos[a][0], (float)pos[a][1], (float)pos[a][2], 0.0f);
    if (cfg_.mixedPrecision) {  // hi + lo holds the double input (and a restart.chk) to ~48 bits
      // volatile: the optimizer may otherwise treat (double)(float)x as x and fold the low word to zero
      volatile float hx = hp[a].x, hy = hp[a].y, hz = hp[a].z;
      hlo[a] = make_float4((float)(pos[a][0] - (double)hx), (float)(pos[a][1] - (double)hy),
                           (float)(pos[a][2] - (double)hz), 0.0f);
    }
    hv[a] = isSite[a] ? make_float4(0.f, 0.f, 0.f, 0.f)  // massless: never integrated
                      : make_float4((float)v0[a][0], (float)v0[a][1], (float)v0[a][2], (float)(1.0 / mass[a]));
  }
  pos_.upload(hp, stream_);
  if (cfg_.mixedPrecision) posLo_.upload(hlo, stream_);
  if (!top_.vsites.empty()) {
    std::vector<int> site;
    std::vector<int4> par;
    std::vector<float4> w;
    for (auto& v : top_.vsites) {
      site.push_back(v.atom);
      par.push_back(make_int4(v.p[0], v.p[1], v.n > 2 ? v.p[2] : -1, 0));
      w.push_back(make_float4((float)v.w[0], (float)v.w[1], v.n > 2 ? (float)v.w[2] : 0.f, 0.f));
    }
    vsiteAtom_.upload(site, stream_);
    vsiteParent_.upload(par, stream_);
    vsiteWeight_.upload(w, stream_);
    if (!forceExt_.size()) { forceExt_.resize(n_); forceExt_.zero(stream_); }
    log_printf("# Virtual sites: %zu (massless, two/three-particle averages)\n", top_.vsites.size());
  }
  vel_.upload(hv, stream_);
  log_printf("# Precision: %s\n", cfg_.mixedPrecision ? "mixed (float-float positions, float forces)" : "single");
  posOld_.resize(n_);
  force_.resize(n_);
  forcePme_.resize(n_);
  reduce_.resize(2);
  energy_.resize(kNumEnergyTerms + nRestraints_ + 2);  // + intermolecular repulsion, implicit solvent
  if (gbParams_) {
    if (cfg_.barostat) fail("implicit solvent with a barostat is not supported");
    gb_ = std::make_unique<GbForce>(*gbParams_);
    if (!forceExt_.size()) { forceExt_.resize(n_); forceExt_.zero(stream_); }
  }
  images_.resize(n_);
  images_.zero(stream_);
  if (!checkpointImages_.empty()) images_.upload(checkpointImages_, stream_);
  if (nRestraints_) {
    restraints_ = std::make_unique<Restraints>(in.restraints, n_);
    forceExt_.resize(n_);
    forceExt_.zero(stream_);
  }
  for (const auto& r : in.repulsions) {
    log_printf("# Intermolecular repulsion: \"%s\" (%zu atoms)%s, sigma %.3f A, epsilon %.4g kcal/mol\n", r.sel.c_str(),
                r.g1.size(), r.sel2.empty() ? "" : strfmt(" vs \"%s\" (%zu atoms)", r.sel2.c_str(), r.g2.size()).c_str(),
                r.sigma, r.epsilon);
    if (!forceExt_.size()) { forceExt_.resize(n_); forceExt_.zero(stream_); }
    if (r.g1.empty() || r.g2.empty()) continue;  // no atoms: no force (as ACEMD 4)
    Repulsion rp;
    std::vector<unsigned char> member(n_, 0);
    for (int a : r.g1) member[a] |= 1;
    for (int a : r.g2) member[a] |= 2;
    rp.g1.upload(r.g1, stream_);
    rp.g2.upload(r.g2, stream_);
    rp.member.upload(member, stream_);
    rp.body.upload(r.body, stream_);
    rp.sigma = (float)r.sigma;
    rp.epsilon = (float)r.epsilon;
    repulsions_.push_back(std::move(rp));
  }
  molRef_.upload(molecule_reference_atoms(top_), stream_);

  if (!seed_) seed_ = cfg_.seed ? cfg_.seed : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
  integrator_ = std::make_unique<Integrator>(n_, dtAkma, cfg_.langevin ? cfg_.langevindamping : 0.0, cfg_.timestep,
                                             cfg_.langevintemp, seed_);

  // Setup as deven_prepare: wrap, constrain positions (without adding velocity) and velocities. A run continued
  // from restart.chk keeps the stored state untouched (bit-identical continuation).
  if (!fromCheckpoint) wrap_coordinates();
  update_vsites(stream_);
  if (constraints_) {
    DeviceBuffer<float4> velSave(n_);
    CUDA_CHECK(cudaMemcpyAsync(velSave.data(), vel_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(posOld_.data(), pos_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
    // ACEMD 4 (OpenMM) evaluates step 0 at the input positions; constraints are imposed by the first step
    if (std::getenv("ACEMD_PROJECT_INITIAL")) {
      if (pos_lo()) posLo_.zero(stream_);
      constraints_->positions(pos_.data(), posOld_.data(), vel_.data(), stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(vel_.data(), velSave.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
    if (!fromCheckpoint) constraints_->velocities(pos_.data(), vel_.data(), stream_);
    check_constraints();
  }
  // Initial temperature: rescale exactly to the requested value (deven/setvelocity.cpp)
  if (randomVelocities) {
    integrator_->remove_com_motion(vel_.data(), stream_);
    double ke = integrator_->kinetic_energy(vel_.data(), stream_);
    double t = 2 * ke / (dof_ * kBoltzmann);
    vel_.download(hv, stream_);
    float f = (float)std::sqrt(cfg_.temperature / t);
    for (auto& v : hv) { v.x *= f; v.y *= f; v.z *= f; }
    vel_.upload(hv, stream_);
    log_printf("# Setting velocity field T=%.6fK\n", cfg_.temperature);
  }

  // Nonbonded and PME
  double alpha = cfg_.pme ? ewald_coefficient(cfg_.cutoff, cfg_.pmetolerance) : 0.0;
  // Small boxes (fewer than 5 cells of half the pair-list distance per axis): all-pairs direct space and an
  // ordinary B-spline PME chosen as OpenMM does (tolerance 5e-4, order 5), instead of the cell list and BCC mesh
  smallBox_ = nonperiodic_ || !Nonbonded::fits_cell_grid(box_, (float)cfg_.pairlistdist, 0.f);
  bmeshOpenmm_ = smallBox_ || (cfg_.openmmPme && cfg_.pme);
  if (bmeshOpenmm_) {
    if (cfg_.ljpme) fail(smallBox_ ? "LJ-PME is not supported for boxes this small" : "pmemode openmm does not support LJ-PME");
    if (!smallBox_) log_printf("# pmemode openmm: Gaussian Ewald split and B-spline PME as OpenMM (tolerance 5e-4, order 5)\n");
    cfg_.esp = false;
    cfg_.bccmesh = false;
    if (cfg_.pme) alpha = systemPmeAlpha_ > 0 ? systemPmeAlpha_ : std::sqrt(-std::log(2.0 * systemPmeTolerance_)) / cfg_.cutoff;
  }
  if (cfg_.ljpme) {
    // One cutoff for LJ and Coulomb: the input cutoff, or longer if the BCC mesh needs it
    const double Lmax = std::max({boxDims_[0], boxDims_[1], boxDims_[2]});
    if (cfg_.pme && cfg_.esp && cfg_.bccmesh && !std::getenv("ACEMD_ELECTRO_CUTOFF"))
      cfg_.cutoff = std::max(cfg_.cutoff, (cfg_.bccratio > 0 ? cfg_.bccratio :  // LJ-PME: unchanged by the new defaults
                                           cfg_.bccratio == 0 || cfg_.fastmode ? kBccMinRatio : kBccFixedRatio) * Lmax);
    cfg_.switching = false;
    cfg_.compactlj = false;
    cfg_.pairlistdist = cfg_.cutoff + 1.5;
  }
  NonbondedParams np{(float)cfg_.cutoff, (float)cfg_.pairlistdist, cfg_.switching, (float)cfg_.switchdist,
                     (float)alpha};
  np.openmmSwitch = cfg_.openmmswitch;  // default: ACEMD 2's switch over the System's range (the LJ ramp below replaces either)
  np.allPairs = nonperiodic_;
  np.allowBlackwellTensor = constraints_ && !top_.charmm && top_.vsites.empty() && !in.sys.gb &&
                           in.restraints.empty() && in.repulsions.empty() && !cfg_.barostat &&
                           !cfg_.deterministic && !cfg_.fastmode && !cfg_.compactlj && !cfg_.openmmswitch;
  if (!cfg_.pme) np.rfDielectric = (float)cfg_.rfDielectric;
  const bool esp = cfg_.pme && cfg_.esp;
  // The automatic BCC design is validated up to ACEMD 4's default 9 A cutoff. With a longer LJ cutoff and the LJ
  // switch, its short Coulomb list leaked energy (CHARMM dhfr, 12 A / 10 A switch, 0.5 fs: +1.7 K/ns NVE drift, against
  // +0.03 with the prolate mesh and -0.07 with OpenMM-style PME), so longer cutoffs use the prolate mesh.
  constexpr double kBccMaxCutoff = 9.0;
  double rigidWaterChargeFraction = 0.;
  if (esp) {
    const char* cutoffOverride = std::getenv("ACEMD_ELECTRO_CUTOFF");
    const double electroCut = cutoffOverride ? std::stod(cutoffOverride) : cfg_.cutoff;
    if (!(electroCut > 0.0 && electroCut <= cfg_.cutoff)) fail("electrostatic cutoff must be in (0, cutoff]");
    // BCC: two cosets whose near split and influence are fitted at setup for this box and the topology's rigid
    // water (bcc_ortho.cpp, from ants_swarm; no coordinates or forces enter). Start at 32^3 with the shortest cutoff,
    // from 2.42 x the coarsest grid spacing up in two 10% steps, whose model force RMS is within 0.009 kcal/mol/A, for
    // water-rich boxes of moderate aspect only. LJ-PME (one cutoff) and bccratio > 0 fit a fixed cutoff. Else ESP.
    const auto [lo, hi] = std::minmax_element(boxDims_.begin(), boxDims_.end());
    if (cfg_.bccmesh && !cutoffOverride && cfg_.cutoff <= kBccMaxCutoff + 1e-9) {
      const double hmin = *lo / 32, hmax = *hi / 32;
      const double q2 = std::inner_product(top_.charge.begin(), top_.charge.end(), top_.charge.begin(), 0.0);
      double qw2 = 0, oh = 0, hh = 0;  // charge-square weighted rigid three-site water geometry
      for (const auto& g : cs.clusters) if (g.isWater) {
        const double o = top_.charge[g.atom[0]], h = top_.charge[g.atom[1]], j = top_.charge[g.atom[2]];
        if (std::fabs(o + h + j) > 1.e-4 || std::fabs(h - j) > 1.e-4) continue;
        const double qw = o * o + h * h + j * j;
        qw2 += qw;
        oh += qw * std::sqrt(g.d2[0]);
        hh += qw * std::sqrt(g.d2[2]);
      }
      const double w = q2 > 0 ? std::min(1., qw2 / q2) : 0.;
      rigidWaterChargeFraction = w;
      const double roh = qw2 > 0 ? oh / qw2 : .9572, rhh = qw2 > 0 ? hh / qw2 : 1.5139006545273224;
      // composed near split (with the force budget, or fastmode) only where the measured kernels use it (switched LJ,
      // packable types); an explicit bccratio without fastmode keeps the unrestricted fit
      const bool formFit = (cfg_.fastmode || cfg_.bccratio <= 0) && cfg_.switching && top_.nLjTypes <= 32 && q2 > 0;
      const double squareBudget = formFit ? .009 * std::sqrt(n_) / (kCoulomb * q2) : 0.;
      auto fit = [&](double rc) { return make_bcc_ortho(boxDims_, rc, w, 1, w, roh, rhh, squareBudget); };
      const double fixedCut = cfg_.ljpme ? cfg_.cutoff : std::max(0., cfg_.bccratio) * *hi;
      if (fixedCut > 0) {
        if (fixedCut <= electroCut + 1e-9 && 2 * fixedCut < *lo) esp_ = fit(fixedCut);
      } else if (hmin >= 1.75 && hmax <= env_num("ACEMD_BCC_HMAX", 2.9) && hmax <= 1.45 * hmin && qw2 > 0 && qw2 >= .80 * q2) {
        double rc = env_num("ACEMD_BCC_MINRATIO", kBccMinRatio) * *hi;
        for (int k = 0; k < 3 && rc <= electroCut; ++k) {
          auto trial = fit(rc);
          const double rms = kCoulomb * trial.bccPairForceRms * q2 / std::sqrt(n_);  // a model, not a bound
          if (std::isfinite(rms) && rms <= .009) {
            esp_ = std::move(trial);
            log_printf("# BCC selection: model force RMS %.6g kcal/mol/A; water charge-square fraction %.4f\n", rms, w);
            break;
          }
          const double next = std::min(electroCut, 1.10 * rc);
          if (next <= rc) break;
          rc = next;
        }
      }
      if (!esp_.bcc && cfg_.bccratio < 0 && !cfg_.ljpme) {
        // automatic: outside the budget model's domain (box size, aspect, water fraction) or budget, a fixed ratio
        // with the unrestricted fit. The domain is that of the earlier ratio (longest edge up to 113 A for a 9 A
        // cutoff): longer boxes have not been tested with two 32^3 meshes and use the prolate mesh
        const double rc = kBccFallbackRatio * *hi;
        if (kBccFixedRatio * *hi <= electroCut + 1e-9 && 2 * rc < *lo) {
          esp_ = make_bcc_ortho(boxDims_, rc, w, 1, w, roh, rhh, 0.);
          log_printf("# BCC selection: outside the force-budget model, fixed cutoff %.4f A\n", rc);
        }
      }
      // Refine the lattice rather than expand the near list, but keep the same
      // P4 window and analytic error model. Stay in the calibrated spacing and
      // water domain, and use no more model error than the existing split.
      // The choice depends on the System, its cutoff and the skin (work model),
      // not on the time step; the error model screens every candidate.
      const bool defaultMesh = !std::getenv("ACEMD_BCC_LEGACY_GRID") &&
                               !std::getenv("ACEMD_BCC_HMAX") &&
                               !std::getenv("ACEMD_BCC_MINRATIO") && !std::getenv("ACEMD_BCC_COMPOSED_NEAR");
      const double skin=cfg_.pairlistdist-cfg_.cutoff;
      if (defaultMesh && esp_.bcc && cfg_.bccratio<0 && !cfg_.ljpme && !cfg_.barostat && !box_.tri &&
          !cfg_.deterministic && !cfg_.fastmode && !cfg_.compactlj && !cfg_.openmmswitch &&
          !top_.charmm && top_.vsites.empty() && !gbParams_ && nRestraints_==0 && nRepulsions_==0 &&
          cfg_.switching && top_.nLjTypes<=32 &&
          hmax<=1.45*hmin && w>=.80 && q2>0.) {
        const double qScale=kCoulomb*q2/std::sqrt(n_);
        const double rmsBudget=std::min(.009, qScale*esp_.bccPairForceRms);
        const double volume=boxDims_[0]*boxDims_[1]*boxDims_[2];
        const double fLJ=bcc_lj_pair_fraction(top_);
        const auto work = [&](const EspSplit& split) {
          return bcc_work(split,n_,volume,fLJ,cfg_.cutoff,skin,!split.bccNearSquare.empty());
        };
        double best=.92*work(esp_);
        const double baseCut=esp_.rc;
        for (int N : {40,48}) {
          // Use the same geometry range as stock. A support of 2.52 cells is
          // close to the window's design value (2.4) while reducing aliasing.
          const double rc=2.52 * *hi/N;
          if (*lo/N<1.75 || *hi/N>2.9 || !(rc<baseCut)) continue;
          EspSplit model;
          model.bccN=N;model.rc=rc;
          // Optimistic cost bound: no point fitting if even the cheaper form
          // of the direct kernel cannot win.
          if (bcc_work(model,n_,volume,fLJ,cfg_.cutoff,skin,true)>=best) continue;
          auto trial=make_bcc_ortho(boxDims_,rc,w,1,w,roh,rhh,squareBudget,N);
          const double rms=qScale*trial.bccPairForceRms, cost=work(trial);
          if (!(rms<=rmsBudget && cost<best)) continue;
          best=cost;
          esp_=std::move(trial);
        }
        if (esp_.bccN!=32)
          log_printf("# Refined BCC lattice: model force RMS %.6g kcal/mol/A (budget %.6g); cost %.3g equivalent list slots\n",
                     qScale*esp_.bccPairForceRms,rmsBudget,best);
      }
    }
    if (!esp_.bcc) {
      // Prolate mesh. On the fast LJ path (ramp for a 7.5-9 A switch) Coulomb's direct space must end inside the
      // ramp (8.2 A): use a shorter Coulomb cutoff with the grid spacing scaled by the same factor, so the split and
      // its accuracy relative to the grid are unchanged (ACEMD_PROLATE_RAMP_RC: that cutoff, default 7.5 A; Cellulose: 4.8e-4 force error, OpenMM default 5.1e-4).
      double rc = electroCut, spacing = cfg_.espgridspacing;
      if (cfg_.compactlj && cfg_.switching && cfg_.cutoff == kLJOriginalCut && cfg_.switchdist == kLJOriginalSwitch &&
          !cutoffOverride && !cfg_.ljpme) {
        const char* r = std::getenv("ACEMD_PROLATE_RAMP_RC");
        rc = r ? std::stod(r) : 7.5;
        if (!(rc > 0.0 && rc < kLJSharedCut)) fail("ACEMD_PROLATE_RAMP_RC must be in (0, %.2f) A", (double)kLJSharedCut);
        spacing *= rc / electroCut;
        log_printf("# Prolate mesh for the LJ ramp: Coulomb direct space %.2f A, grid spacing %.3f A\n", rc, spacing);
      }
      spacing = env_num("ACEMD_ESP_GRIDSPACING", spacing);
      esp_ = make_esp_split(rc, env_num("ACEMD_ESP_TOLERANCE", cfg_.esptolerance), kEspSplitDegree);
      make_esp_window(esp_, cfg_.espwindow, cfg_.espbandwidth);
      cfg_.pmegridspacing = spacing;
    }
    if (esp_.bcc) {
      cfg_.pmegrid = {esp_.bccN, esp_.bccN, esp_.bccN};
      log_printf("# Coulomb: BCC %d cubed, two cosets, %d-point assignments, %.4f A direct support\n",
                  esp_.bccN, esp_.P, esp_.rc);
    }
    np.esp = &esp_;
  }
  if (cfg_.compactlj && esp && cfg_.switching &&
      cfg_.cutoff == kLJOriginalCut && cfg_.switchdist == kLJOriginalSwitch &&
      esp_.rc < kLJCompactCut && compact_lj_estimated_rms(top_, boxDims_) <= kLJCompactBudget) {
    // Keep the same cell tiling and skin, shorten only the ordinary LJ list.
    // fastmode: the compact switch / shared ramp replaces the OpenMM switch for ordinary pairs; exclusion and
    // scaled 1-4 corrections then use the CHARMM switch over the System's 7.5-9 A.
    np.openmmSwitch = false;
    // Preserve the requested cutoff for electrostatic exclusions and scaled 1–4 LJ.
    np.minCellEdge = .5f * np.pairlist;
    np.corrCutoff = np.cutoff;
    np.corrSwitchdist = np.switchdist;
    np.pairlist -= np.cutoff - kLJCompactCut;
    np.cutoff = kLJCompactCut;
    np.switchdist = kLJCompactSwitch;
    if (std::getenv("ACEMD_NO_SHARED_LJ")==nullptr && top_.nLjTypes<=32 && esp_.rc<kLJSharedCut) {
      double estimate;
      const float a=shared_lj_alpha(top_,boxDims_,kLJSharedSwitch,kLJSharedCut,np.corrSwitchdist,np.corrCutoff,estimate);
      if (estimate<=kLJCompactBudget) {
        np.sharedRamp=true;
        np.sharedAlpha=a;
        np.pairlist+=kLJSharedCut-np.cutoff;
        np.cutoff=kLJSharedCut;
        np.switchdist=kLJSharedSwitch;
        log_printf("# Shared conservative ordinary LJ ramp %.6f..%.6f A, list %.6f A, alpha %.9g, predicted RMS %.7f\n",
                    np.switchdist,np.cutoff,np.pairlist,a,estimate);
      }
    }
    if (!np.sharedRamp)
      log_printf("# Moment-preserving ordinary LJ switch %.3f–%.3f A, list %.3f A (compactlj off disables)\n",
                  np.switchdist, np.cutoff, np.pairlist);
  }
  // Shorten only ordinary LJ in the validated, water-rich BCC path. Do not
  // modify either explicit switch choice or the legacy fastmode approximation.
  if (!cfg_.fastmode && !cfg_.compactlj && !cfg_.openmmswitch && cfg_.switching &&
      esp_.bcc && !smallBox_ && !box_.tri && cfg_.bccratio <= 0. && rigidWaterChargeFraction >= .80 &&
      !cfg_.ljpme && !cfg_.barostat && !cfg_.deterministic && !gbParams_ &&
      !top_.charmm && top_.vsites.empty() && nRestraints_ == 0 && nRepulsions_ == 0 && top_.nLjTypes <= 32 &&
      !std::getenv("ACEMD_NO_C2_LJ")) {
    // Propose moving the outer support in by 40% of the original switching
    // width. Start just below the original switch to spread the change in
    // force over the band, rather than concentrate it at the old cutoff.
    const float width = np.cutoff - np.switchdist;
    const float a = np.switchdist - width / 30.f, b = np.cutoff - .40f * width;
    if (b > float(esp_.rc)) {
      const auto fit = fit_c2_lj(top_, boxDims_, a, b, np.switchdist, np.cutoff);
      constexpr double c2ForceBudget = .0072;  // kcal/mol/A (80% of the BCC model budget)
      if (fit.rms <= c2ForceBudget) {
        // Keep skin, cell geometry, exclusions, 1-4 pairs and tail coefficient.
        np.minCellEdge = .5f * np.pairlist;
        np.corrCutoff = np.cutoff;
        np.corrSwitchdist = np.switchdist;
        np.pairlist -= np.cutoff - b;
        np.cutoff = b;
        np.switchdist = a;
        np.sharedRamp = 2;
        np.c2RampC0 = fit.c0;
        np.c2RampC1 = fit.c1;
        log_printf("# Model-screened C2 ordinary LJ %.4f..%.4f A, list %.4f A, force RMS %.6g kcal/mol/A\n",
                   a, b, np.pairlist, fit.rms);
      }
    }
  }
  double ljpmeBeta = 0.0;
  if (cfg_.ljpme) {
    ljpmeBeta = dispersion_beta(cfg_.cutoff, cfg_.ljpmetolerance);
    np.ljpmeBeta = (float)ljpmeBeta;
    // Cells larger than half the list (measured best for a 6.5 A cutoff: 0.7 x the list radius)
    // Cells larger than half the list (swept 0.6-0.8 x the list with skins 1.0-2.0 A: 0.7-0.8 and 1.5 A best), but
    // a brick of two cells plus the drift margin must span at most 6 points of the 32^3 BCC mesh, the tile of the
    // fused Coulomb + dispersion kernels: edge <= 3 h - skin/2 on every axis.
    float edge = 0.7f * np.pairlist;
    if (esp_.bcc)
      for (int d = 0; d < 3; ++d) {
        const double h = boxDims_[d] / 32.0, emax = 3.0 * h - 0.5 * (np.pairlist - np.cutoff);
        const int n = (int)std::ceil(boxDims_[d] / emax - 1e-9);   // cells needed so that L/n <= emax
        edge = std::min(edge, (float)(boxDims_[d] / n));
      }
    np.minCellEdge = std::max(edge, 0.5f * np.pairlist);
  }
  std::vector<int> rigidBody(n_, -1);  // SETTLE/M-SHAKE waters are rigid triangles
  for (size_t c = 0; c < cs.clusters.size(); ++c)
    if (cs.clusters[c].isWater)
      for (int k = 0; k < 3; ++k) rigidBody[cs.clusters[c].atom[k]] = (int)c;
  // The extra role-list policy is for ordinary constrained, fixed-box BCC MD at any cutoff, time step and skin (the
  // travel budgets scale with the skin, and the stencil fit falls back), and for minimization, which rebuilds the
  // lists at every evaluation. The untested features (docs/ENGINE.md) keep their existing policy.
  np.modelRole3 = cfg_.bccratio < 0 && constraints_ && !fromCheckpoint &&
                  !cfg_.barostat && !cfg_.deterministic && !cfg_.ljpme &&
                  !cfg_.fastmode && !cfg_.compactlj && !cfg_.openmmswitch && !top_.charmm &&
                  top_.vsites.empty() && !gb_ && !nRestraints_ && !nRepulsions_;
  // Keep untested integration and nonbonded modes on their original force path.
  np.splitCorrections = !cfg_.deterministic && !cfg_.fastmode && !cfg_.barostat && !cfg_.ljpme &&
                        !top_.charmm && !forceExt_.size() && !resumedFromCheckpoint_ && !nonperiodic_ &&
                        !box_.tri && constraints_ &&
                        std::getenv("ACEMD_INLINE_CORRECTIONS") == nullptr;
  nonbonded_ = std::make_unique<Nonbonded>(top_, np, box_, rigidBody);
  np_ = np;
  // Trajectory format does not change the force path: output/energy steps
  // retain the original kernels, and the XTC/DCD writers are unchanged.
  if (nonbonded_->has_split_corrections() && !smallBox_ && !gbParams_ && top_.vsites.empty() &&
      !nRestraints_ && !nRepulsions_) {
    const auto& active = nonbonded_->active_corrections();
    bonded_->prepare_tiles(active.data(), int(active.size()));
  }
  rigidBody_ = rigidBody;
  espRc0_ = esp_.rc;
  designBox_ = boxDims_;
  if (cfg_.barostat) {
    if (cfg_.ljpme) fail("LJ-PME with the barostat is not supported");
    const bool iso = !(cfg_.barostatanisotropic || cfg_.barostatconstratio || cfg_.barostatconstxy);
    if (box_.tri && !iso) fail("triclinic boxes support only the isotropic barostat");
    if (esp_.bcc && !iso) fail("internal: anisotropic barostat needs the prolate mesh");
    const std::vector<int> ref = molecule_reference_atoms(top_);
    std::vector<int> idx(n_, -1), compact(n_, -1), count;
    for (int a = 0; a < n_; ++a) {
      if (compact[ref[a]] < 0) { compact[ref[a]] = (int)count.size(); count.push_back(0); }
      idx[a] = compact[ref[a]];
      ++count[idx[a]];
    }
    nMol_ = (int)count.size();
    std::vector<float> inv(nMol_);
    for (int m = 0; m < nMol_; ++m) inv[m] = 1.0f / count[m];
    molIndex_.upload(idx);
    molInvCount_.upload(inv);
    molSum_.resize(3 * (size_t)nMol_);
    baroPos_.resize(n_);
    if (cfg_.mixedPrecision) baroPosLo_.resize(n_);
    baroForce_.resize(n_);
    volumeScale_ = 0.01 * boxDims_[0] * boxDims_[1] * boxDims_[2];
    baroRng_ = seed_ ^ 0x9e3779b97f4a7c15ull;
    log_printf("# Monte Carlo barostat: %.5g bar, %s, every 25 steps, %d molecules\n", cfg_.barostatpressure,
                iso ? "isotropic" : cfg_.barostatanisotropic ? "anisotropic" : cfg_.barostatconstxy ? "constant xy"
                                                                                                 : "constant x/y ratio",
                nMol_);
  }
  forceNb_.resize(nonbonded_->force_stride());
  if (cfg_.pme && bmeshOpenmm_) {
    std::vector<float> c(n_);
    for (int a = 0; a < n_; ++a) c[a] = (float)(top_.charge[a] * std::sqrt(kCoulomb));
    const std::array<double, 3> b{boxDims_[0], boxDims_[1], boxDims_[2]};
    std::array<int, 3> grid = openmm_pme_grid(b, alpha, systemPmeTolerance_);
    if (systemPmeGrid_[0] > 0) grid = systemPmeGrid_;
    disp_ = std::make_unique<DispPme>(c, grid, alpha, b, nullptr, 5, true, boxTilt_);
    forceDisp_.resize(n_);
    forceDisp_.zero();
    int low, high;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
    CUDA_CHECK(cudaStreamCreateWithPriority(&dispStream_, cudaStreamNonBlocking, high));
    CUDA_CHECK(cudaEventCreateWithFlags(&dispFork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&dispJoin_, cudaEventDisableTiming));
  } else if (cfg_.pme) {
    std::array<int, 3> K = cfg_.pmegrid;
    for (int d = 0; d < 3; ++d)
      if (K[d] <= 0) K[d] = pme_grid_size(boxDims_[d], cfg_.pmegridspacing);
    // Keep the legacy path for features not covered by the cell-list MD checks (minimization never uses the plan:
    // it evaluates with energies).
    const bool flexSpread = !cfg_.ljpme && !cfg_.barostat && !cfg_.deterministic && !cfg_.fastmode &&
                            !top_.charmm && top_.vsites.empty() && cs.nWaters>0;
    const bool allowGatherPlan = flexSpread && constraints_ && !box_.tri && !nonperiodic_ &&
        !fromCheckpoint && !gb_ && !nRestraints_ && !nRepulsions_ && !forceExt_.size();
    pme_ = std::make_unique<Pme>(top_.charge, K, alpha, boxDims_, esp ? &esp_ : nullptr, flexSpread, allowGatherPlan);
  }
  if (cfg_.ljpme) {
    std::vector<float> c(n_);
    for (int a = 0; a < n_; ++a) c[a] = nonbonded_->c6_per_type()[top_.ljType[a]];
    const std::array<double, 3> b{boxDims_[0], boxDims_[1], boxDims_[2]};
    std::vector<float4> p0;
    pos_.download(p0, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (pme_ && pme_->supports_dispersion() && cfg_.ljpmegrid == 0 && !std::getenv("ACEMD_LJPME_SEPARATE")) {
      // Combined mesh: dispersion on the Coulomb BCC lattice, spread / transformed / gathered in the same pass
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<double> si(esp_.bccSI.begin(), esp_.bccSI.end());
      const double L[3] = {boxDims_[0], boxDims_[1], boxDims_[2]};
      const BccDispersion d = design_bcc_dispersion(L, si, ljpmeBeta, 32);
      double s1 = 0, s2 = 0;
      for (float v : c) { s1 += v; s2 += (double)v * v; }
      pme_->enable_dispersion(c, d.plus, d.minus, d.selfPerC2 * s2 + d.zeroMode * s1 * s1);
      log_printf("# LJ-PME dispersion on the Coulomb BCC mesh (combined pass), designed in %.2f s\n",
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else {
      std::array<int, 3> dg = dispersion_grid(b, ljpmeBeta, cfg_.ljpmetolerance);
      if (cfg_.ljpmegrid > 0) dg = {cfg_.ljpmegrid, cfg_.ljpmegrid, cfg_.ljpmegrid};
      disp_ = std::make_unique<DispPme>(c, dg, ljpmeBeta, b, &p0, cfg_.ljpmeorder);
      forceDisp_.resize(n_);
      forceDisp_.zero();
      int low, high;
      CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
      CUDA_CHECK(cudaStreamCreateWithPriority(&dispStream_, cudaStreamNonBlocking, high));
      CUDA_CHECK(cudaEventCreateWithFlags(&dispFork_, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&dispJoin_, cudaEventDisableTiming));
    }
    log_printf("# LJ-PME: one cutoff %.4f A for LJ and Coulomb, list %.4f A, dispersion beta %.4f /A\n",
                cfg_.cutoff, cfg_.pairlistdist, ljpmeBeta);
  }
  if (cfg_.deterministic) {
    bonded_->set_deterministic(true);
    if (bondedFull_) bondedFull_->set_deterministic(true);
    if (disp_) disp_->set_deterministic(true);
    if (restraints_) restraints_->set_deterministic(true);
    log_printf("# Deterministic force sums%s\n", smallBox_ ? "" : " (bonded and restraints; the cell-list pair kernel is not)");
  }
  nonbonded_->update(pos_.data(), true, stream_);
  log_printf("# Cutoff %.2f A%s, pairlist %.2f A, %s, timestep %.3f fs\n", cfg_.cutoff,
              cfg_.switching ? strfmt(" (LJ switched from %.2f)", cfg_.switchdist).c_str() : "", cfg_.pairlistdist,
              cfg_.langevin ? strfmt("Langevin (middle) %.1f K, %.3f/ps", cfg_.langevintemp, cfg_.langevindamping).c_str()
                            : "NVE",
              cfg_.timestep);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

Simulation::~Simulation() {
  if (pmeFork_) cudaEventDestroy(pmeFork_);
  if (pmeJoin_) cudaEventDestroy(pmeJoin_);
  if (pmeStream_) cudaStreamDestroy(pmeStream_);
  if (gridZeroJoin_) cudaEventDestroy(gridZeroJoin_);
  if (lateMeshJoin_) cudaEventDestroy(lateMeshJoin_);
  if (lateMeshStream_) cudaStreamDestroy(lateMeshStream_);
  if (bondFork_) cudaEventDestroy(bondFork_);
  if (bondJoin_) cudaEventDestroy(bondJoin_);
  if (nbZeroJoin_) cudaEventDestroy(nbZeroJoin_);
  if (bondStream_) cudaStreamDestroy(bondStream_);
  if (dispFork_) cudaEventDestroy(dispFork_);
  if (dispJoin_) cudaEventDestroy(dispJoin_);
  if (dispStream_) cudaStreamDestroy(dispStream_);
  if (csv_) std::fclose(csv_);
  if (stream_) cudaStreamDestroy(stream_);
}

void Simulation::wrap_coordinates() {
  if (nonperiodic_) return;  // positions stay as they are (the box is only a large frame)
  int b = blocks_for(n_, kThreads);
  molecule_shift_kernel<<<b, kThreads, 0, stream_>>>(n_, pos_.data(), molRef_.data(), box_, posOld_.data());
  apply_shift_kernel<<<b, kThreads, 0, stream_>>>(n_, pos_.data(), pos_lo(), posOld_.data(), images_.data(), box_);
  CUDA_CHECK_LAUNCH();
}

void Simulation::check_constraints() {
  if (constraints_) {
    int f = constraints_->failures(stream_);
    if (f) log_printf("# WARNING: constraints (SETTLE/M-SHAKE) failed for %d groups\n", f);
  }
}

// Force groups are computed into their own buffers and summed per atom.
// PME runs on its own (higher-priority) stream, concurrently with the bonded and nonbonded terms.
ForceParts Simulation::compute_forces(bool withEnergy, bool sum, bool buildPairs, int activeSchedule) {
  if (withEnergy) energy_.zero(stream_);
  const bool runPme = pme_ != nullptr;
  if (runPme) {
    // PME on its own (high-priority) stream, concurrent with the bonded and direct-space kernels
    if (activeSchedule & 8) {
      // stepBody enqueued both mutually exclusive spread branches and their join.
      pme_->finish_spread(nonbonded_->cells(), box_, forcePme_.data(), pmeStream_);
    } else {
      CUDA_CHECK(cudaEventRecord(pmeFork_, stream_));
      CUDA_CHECK(cudaStreamWaitEvent(pmeStream_, pmeFork_, 0));
      pme_->compute(nonbonded_->cells(), box_, forcePme_.data(), true, energy_.data(), withEnergy, 1.0f, pmeStream_,
                    activeSchedule & 1);
    }
    CUDA_CHECK(cudaEventRecord(pmeJoin_, pmeStream_));
  }
  if (disp_ && !dispLaunched_) launch_dispersion(withEnergy);  // unless stepBody started it after the drift
  dispLaunched_ = false;
  // On an ordinary MD step, sparse topology corrections can proceed concurrently with the
  // pair CTAs as soon as the cell order and zeroed direct-space force buffer are available.
  // Keep the original ordering/rounding for energies, minimization and deterministic runs.
  const bool split = !withEnergy && nonbonded_->has_split_corrections();
  const bool fusedCorr = split && bonded_->fuses_corrections();
  const bool separateCorr = split && !fusedCorr;
  if (separateCorr) {
    if (activeSchedule & 2) CUDA_CHECK(cudaStreamWaitEvent(stream_, nbZeroJoin_, 0));
    else forceNb_.zero(stream_);
  }
  // bonded terms on their own stream, concurrent with the pair kernel (only the integrator needs them)
  if (!(activeSchedule & 4) || separateCorr) {
    CUDA_CHECK(cudaEventRecord(bondFork_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(bondStream_, bondFork_, 0));
    if (separateCorr) nonbonded_->split_corrections(pos_.data(), forceNb_.data(), bondStream_);
    if (!(activeSchedule & 4)) {
      bonded_->compute(pos_.data(), box_, energy_.data(), withEnergy, bondStream_,
                       fusedCorr ? nonbonded_->sparse_correction_view() : BccCorrectionsView{});
      launch_restraints(withEnergy, bondStream_);
    }
    CUDA_CHECK(cudaEventRecord(bondJoin_, bondStream_));
  }
  if (!separateCorr && (activeSchedule & 2)) CUDA_CHECK(cudaStreamWaitEvent(stream_, nbZeroJoin_, 0));
  nonbonded_->compute(pos_.data(), forceNb_.data(), energy_.data(), withEnergy, stream_, buildPairs,
                      (activeSchedule & 2) || separateCorr, split);
  if (runPme) CUDA_CHECK(cudaStreamWaitEvent(stream_, pmeJoin_, 0));
  CUDA_CHECK(cudaStreamWaitEvent(stream_, bondJoin_, 0));
  if (disp_) CUDA_CHECK(cudaStreamWaitEvent(stream_, dispJoin_, 0));
  ForceParts fp = bonded_->force_parts(forceNb_.data(), runPme ? forcePme_.data() : nullptr,
                                       force_.data(), nonbonded_->force_slots(), nonbonded_->force_stride(), fusedCorr);
  fp.disp = disp_ ? forceDisp_.data() : nullptr;
  fp.ext = forceExt_.size() ? forceExt_.data() : nullptr;
  if (vsiteAtom_.size()) {  // spread the sites' forces to their parents (all pieces are complete here)
    const int ns = (int)vsiteAtom_.size();
    vsite_forces_kernel<<<blocks_for(ns, kThreads), kThreads, 0, stream_>>>(
        ns, vsiteAtom_.data(), vsiteParent_.data(), vsiteWeight_.data(), fp, reinterpret_cast<float*>(forceExt_.data()), n_);
    CUDA_CHECK_LAUNCH();
  }
  if (sum) bonded_->sum_forces(fp, stream_);
  if (sum && vsiteAtom_.size()) {
    const int ns = (int)vsiteAtom_.size();
    vsite_zero_total_kernel<<<blocks_for(ns, kThreads), kThreads, 0, stream_>>>(ns, vsiteAtom_.data(), force_.data());
    CUDA_CHECK_LAUNCH();
  }
  return fp;
}

bool Simulation::set_box(const std::array<double, 3>& dims) {
  if (box_.tri)  // isotropic scaling of the reduced vectors
    for (double& t : boxTilt_) t *= dims[0] / boxDims_[0];
  boxDims_ = dims;
  box_ = make_box(dims, boxTilt_);
  const EspSplit* esp = nullptr;
  if (esp_.bcc) {  // the design is exact under isotropic scaling: scale its direct-space support
    esp_.rc = espRc0_ * dims[0] / designBox_[0];
    esp = &esp_;
  }
  bool rebuilt = false;
  if (!nonbonded_->set_box(box_, esp, stream_)) {
    log_printf("# Box %.3f x %.3f x %.3f A: rebuilding the cell grid\n", dims[0], dims[1], dims[2]);
    nonbonded_ = std::make_unique<Nonbonded>(top_, np_, box_, rigidBody_);
    forceNb_.resize(nonbonded_->force_stride());
    rebuilt = true;
  }
  if (pme_) pme_->set_box(dims, stream_);
  if (disp_ && disp_->coulomb()) {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    disp_->set_box(dims, boxTilt_);
  }
  nonbonded_->update(pos_.data(), true, stream_);
  return rebuilt;
}

namespace {
double next_uniform(uint64_t& state) {  // splitmix64 -> [0, 1)
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return (z >> 11) * (1.0 / 9007199254740992.0);
}
}  // namespace

bool Simulation::barostat_move(long step, double energyOld) {
  const std::array<double, 3> old = boxDims_;
  const double volume = old[0] * old[1] * old[2];
  const double dV = volumeScale_ * (2.0 * next_uniform(baroRng_) - 1.0);
  const double newVolume = volume + dV;
  if (!(newVolume > 0)) return false;
  double f[3] = {1, 1, 1};
  const double r = newVolume / volume;
  if (cfg_.barostatanisotropic) f[std::min(2, (int)(3.0 * next_uniform(baroRng_)))] = r;
  else if (cfg_.barostatconstxy) f[2] = r;
  else if (cfg_.barostatconstratio) {
    if (next_uniform(baroRng_) < 0.5) f[0] = f[1] = std::sqrt(r);
    else f[2] = r;
  } else f[0] = f[1] = f[2] = std::cbrt(r);
  CUDA_CHECK(cudaMemcpyAsync(baroPos_.data(), pos_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
  if (pos_lo()) CUDA_CHECK(cudaMemcpyAsync(baroPosLo_.data(), pos_lo(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(baroForce_.data(), force_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
  molSum_.zero(stream_);
  mol_sum_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(n_, pos_.data(), pos_lo(), molIndex_.data(),
                                                                     molSum_.data());
  mol_scale_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(
      n_, pos_.data(), pos_lo(), molIndex_.data(), molSum_.data(), molInvCount_.data(), make_float3((float)f[0], (float)f[1], (float)f[2]));
  CUDA_CHECK_LAUNCH();
  update_vsites(stream_);
  bool rebuilt = set_box({old[0] * f[0], old[1] * f[1], old[2] * f[2]});
  compute_forces(true);
  const double energyNew = download_energies().potential();
  const double kT = kBoltzmann * cfg_.langevintemp;
  const double pressure = cfg_.barostatpressure * 1.4393264316e-5;  // bar -> kcal/mol/A^3
  const double w = energyNew - energyOld + pressure * dV - nMol_ * kT * std::log(newVolume / volume);
  const bool accept = std::isfinite(energyNew) && (w <= 0 || next_uniform(baroRng_) < std::exp(-w / kT));
  if (!accept) {
    CUDA_CHECK(cudaMemcpyAsync(pos_.data(), baroPos_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
    if (pos_lo()) CUDA_CHECK(cudaMemcpyAsync(pos_lo(), baroPosLo_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
    rebuilt |= set_box(old);
    CUDA_CHECK(cudaMemcpyAsync(force_.data(), baroForce_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
  }
  // step size adaptation (OpenMM): aim at 25-75 % acceptance
  ++baroAttempts_;
  ++baroTotalAttempts_;
  if (accept) { ++baroAccepted_; ++baroTotalAccepted_; }
  if (baroAttempts_ >= 10) {
    if (baroAccepted_ < 0.25 * baroAttempts_) volumeScale_ /= 1.1;
    else if (baroAccepted_ > 0.75 * baroAttempts_) volumeScale_ = std::min(volumeScale_ * 1.1, 0.3 * newVolume);
    baroAttempts_ = baroAccepted_ = 0;
  }
  return accept || rebuilt;
}

void Simulation::update_vsites(cudaStream_t s) {
  if (!vsiteAtom_.size()) return;
  const int ns = (int)vsiteAtom_.size();
  vsite_positions_kernel<<<blocks_for(ns, kThreads), kThreads, 0, s>>>(ns, vsiteAtom_.data(), vsiteParent_.data(),
                                                                      vsiteWeight_.data(), pos_.data(), pos_lo());
  CUDA_CHECK_LAUNCH();
}

void Simulation::launch_restraints(bool withEnergy, cudaStream_t s) {
  if (!forceExt_.size()) return;  // no restraints, intermolecular repulsion or virtual sites
  // The external-force buffer is rebuilt every step: the restraints (which clear it first) or a clear, then the
  // intermolecular repulsion adds to it; virtual sites add their spread forces after all terms (compute_forces).
  if (restraints_) {
    // k(step): the device step counter is (first step + 1) + step while the forces of `step` are computed
    restraints_->compute(pos_.data(), images_.data(), box_, forceExt_.data(), energy_.data() + kNumEnergyTerms,
                         withEnergy, integrator_->step_data(), integrator_->middle() ? 0 : 1, s);
  } else {
    CUDA_CHECK(cudaMemsetAsync(forceExt_.data(), 0, sizeof(float3) * n_, s));
  }
  double* repEnergy = energy_.data() + kNumEnergyTerms + nRestraints_;
  if (gb_) gb_->compute(pos_.data(), reinterpret_cast<float*>(forceExt_.data()), repEnergy + 1, withEnergy, s);
  for (auto& rp : repulsions_) {
    const float rc = std::pow(2.0f, 1.0f / 6.0f) * rp.sigma;
    repulsion_kernel<<<blocks_for((long)rp.g1.size(), 128), 128, 0, s>>>(
        (int)rp.g1.size(), rp.g1.data(), (int)rp.g2.size(), rp.g2.data(), rp.member.data(), rp.body.data(), pos_.data(),
        box_, rp.sigma * rp.sigma, rp.epsilon, rc * rc, reinterpret_cast<float*>(forceExt_.data()), n_, repEnergy,
        withEnergy);
    CUDA_CHECK_LAUNCH();
  }
}

void Simulation::launch_dispersion(bool withEnergy) {
  CUDA_CHECK(cudaEventRecord(dispFork_, stream_));
  CUDA_CHECK(cudaStreamWaitEvent(dispStream_, dispFork_, 0));
  disp_->compute(nonbonded_->cells(), pos_.data(), forceDisp_.data(),
                 energy_.data() + (disp_->coulomb() ? kERecip : kEVdw), withEnergy, dispStream_);
  CUDA_CHECK(cudaEventRecord(dispJoin_, dispStream_));
}

Energies Simulation::download_energies() {
  std::vector<double> e;
  energy_.download(e, stream_);
  Energies out;
  out.bond = e[kEBond];
  out.angle = e[kEAngle];
  out.dihedral = e[kEDihedral];
  out.ureyBradley = e[kEUreyBradley];
  out.improper = e[kEImproper];
  out.cmap = e[kECmap];
  const double meshConst = disp_ ? disp_->constant_energy() : 0.0;
  const bool coulombMesh = disp_ && disp_->coulomb();
  out.elec = e[kEElec] + e[kERecip] + (pme_ ? pme_->constant_energy() : 0.0) + (coulombMesh ? meshConst : 0.0);
  out.vdw = e[kEVdw] + (coulombMesh ? 0.0 : meshConst) + (pme_ ? pme_->dispersion_constant_energy() : 0.0) +
            dispersionCoefficient_ / (boxDims_[0] * boxDims_[1] * boxDims_[2]);
  out.external.assign(e.begin() + kNumEnergyTerms, e.begin() + kNumEnergyTerms + nRestraints_);
  out.repulsion = e[kNumEnergyTerms + nRestraints_];
  out.implicit = e[kNumEnergyTerms + nRestraints_ + 1];
  return out;
}

// One row of the minimiser's log
void Simulation::report_minimizer(long step, const Energies& e) {
  log_printf("%10ld\t%10.4f\t%10.4f\t%10.4f\t%10.4f\t%10.4f\t%10.4f\n", step, e.bond, e.angle, e.dihedral, e.elec,
              e.vdw, e.potential());
}

std::vector<Vec3> Simulation::download_positions(bool unwrapped) {
  // in double on the host: (hi + lo) + image shift, so outputs keep the mixed-precision positions
  std::vector<float4> h;
  pos_.download(h, stream_);
  std::vector<Vec3> out(n_);
  for (int a = 0; a < n_; ++a) out[a] = {h[a].x, h[a].y, h[a].z};
  if (pos_lo()) {
    std::vector<float4> l;
    posLo_.download(l, stream_);
    for (int a = 0; a < n_; ++a) out[a] = {out[a][0] + l[a].x, out[a][1] + l[a].y, out[a][2] + l[a].z};
  }
  if (unwrapped) {
    std::vector<int4> img;
    images_.download(img, stream_);
    // the float box the wrapping shifts were made with (exactly undone)
    const double L[3] = {box_.L.x, box_.L.y, box_.L.z}, T[3] = {box_.tilt.x, box_.tilt.y, box_.tilt.z};
    for (int a = 0; a < n_; ++a) {
      const int4 m = img[a];
      out[a][0] += m.x * L[0] + m.y * T[0] + m.z * T[1];
      out[a][1] += m.y * L[1] + m.z * T[2];
      out[a][2] += m.z * L[2];
    }
  }
  return out;
}

std::vector<Vec3> Simulation::download_velocities() {
  std::vector<float4> h;
  vel_.download(h, stream_);
  std::vector<Vec3> out(n_);
  for (int a = 0; a < n_; ++a) out[a] = {h[a].x, h[a].y, h[a].z};
  return out;
}

std::string Simulation::out(const std::string& path) const {
  if (cfg_.outputDir.empty() || path.empty() || path[0] == '/') return path;
  return cfg_.outputDir + "/" + path;
}

void Simulation::write_restart(long step) {
  write_namdbin(out("output.coor"), download_positions(true));
  write_namdbin(out("output.vel"), download_velocities());
  write_xsc(out("output.xsc"), step, boxDims_, boxTilt_);
}

// ---------------------------------------------------------------- ACEMD 4 outputs
// restart.chk (this engine's format, not OpenMM's): magic, atoms, step, seed, box, wrapped positions, velocities
// (AKMA), periodic image counts, tilt. Positions are stored exactly as the engine holds them, so a continued run is
// bit-identical to an uninterrupted one in deterministic mode. It is read back by the Python layer
// (acemd/engine.py), which passes the state in the engine input.
namespace {
constexpr char kCheckpointMagic[8] = {'A', 'C', 'E', 'M', 'D', 'C', 'K', '2'};
const char* kCheckpointFile = "restart.chk";
}  // namespace

void Simulation::write_checkpoint(long step) {
  const std::vector<Vec3> p = download_positions(false), v = download_velocities();
  std::vector<int4> img;
  images_.download(img, stream_);
  const std::string file = out(kCheckpointFile), tmp = file + ".tmp";
  std::FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) fail("cannot write '%s'", tmp.c_str());
  int32_t n = n_;
  int64_t st = step;
  std::fwrite(kCheckpointMagic, 1, 8, f);
  std::fwrite(&n, 4, 1, f);
  std::fwrite(&st, 8, 1, f);
  std::fwrite(&seed_, 8, 1, f);
  std::fwrite(boxDims_.data(), 8, 3, f);
  std::fwrite(p.data(), sizeof(Vec3), p.size(), f);
  std::fwrite(v.data(), sizeof(Vec3), v.size(), f);
  std::fwrite(img.data(), sizeof(int4), img.size(), f);
  std::fwrite(boxTilt_.data(), 8, 3, f);  // triclinic tilt (optional trailer; older files end before it)
  std::fclose(f);
  std::rename(tmp.c_str(), file.c_str());
}

void Simulation::write_trajectories(long step) {
  for (TrajectoryWriter* w : {traj_.get(), trajVel_.get(), trajForce_.get()})
    if (w) w->tilt = boxTilt_;
  if (traj_) traj_->write(download_positions(true), boxDims_, step);
  if (trajVel_) trajVel_->write(download_velocities(), boxDims_, step);
  if (trajForce_) {
    std::vector<float4> h;
    force_.download(h, stream_);
    std::vector<Vec3> f(n_);
    for (int a = 0; a < n_; ++a) f[a] = {h[a].x, h[a].y, h[a].z};
    trajForce_->write(f, boxDims_, step);
  }
}

// ACEMD 4 log: output.csv (comma separated, header once) and the same row as a console table.
void Simulation::report_acemd4(long step, const Energies& e, double ke) {
  const double now = wall_seconds();
  const double nsPerStep = cfg_.timestep * 1e-6;
  double meanSpeed = 0, currSpeed = 0, remaining = 0;
  if (step > stepStartTiming_ && now > wallStart_) {
    meanSpeed = (step - stepStartTiming_) * nsPerStep / ((now - wallStart_) / 86400.0);
    remaining = (cfg_.run - step) * (now - wallStart_) / (step - stepStartTiming_);
  }
  if (step > stepLast_ && now > wallLast_) currSpeed = (step - stepLast_) * nsPerStep / ((now - wallLast_) / 86400.0);
  wallLast_ = now;
  stepLast_ = step;
  const double volume = boxDims_[0] * boxDims_[1] * boxDims_[2];
  const double density = totalMass_ / volume * 1.66053906660;  // amu/A^3 -> g/cm^3
  const double temp = dof_ > 0 ? 2.0 * ke / (dof_ * kBoltzmann) : 0.0;
  const time_t done = (time_t)(now + remaining);
  char date[32];
  std::strftime(date, sizeof(date), "%d/%m %H:%M:%S", std::localtime(&done));
  const long rem = (long)remaining;
  char eta[32];
  std::snprintf(eta, sizeof(eta), "%02ld:%02ld:%02ld", rem / 3600, rem / 60 % 60, rem % 60);
  const double progress = cfg_.run > 0 ? 100.0 * step / cfg_.run : 100.0;
  const double nb = e.elec + e.vdw, pot = e.potential();
  std::vector<std::pair<std::string, std::string>> cols = {
      {"Step", std::to_string(step)},
      {"Time (ns)", strfmt("%.2f", step * nsPerStep)},
      {"Progress (%)", strfmt("%.1f", progress)},
      {"Mean speed (ns/day)", strfmt("%.2f", meanSpeed)},
      {"Current speed (ns/day)", strfmt("%.2f", currSpeed)},
      {"Remaining time", eta},
      {"Completion date", date},
      {"Temperature (K)", strfmt("%.2f", temp)},
      {"Volume (A^3)", strfmt("%.2f", volume)},
      {"Density (g/cm^3)", strfmt("%.2f", density)},
      {"Bond", strfmt("%.2f", e.bond)},
      {"Angle", strfmt("%.2f", e.angle)}};
  if (top_.charmm) cols.push_back({"Urey-Bradley", strfmt("%.2f", e.ureyBradley)});
  cols.push_back({"Dihedral", strfmt("%.2f", e.dihedral)});
  if (top_.charmm) {
    cols.push_back({"Improper", strfmt("%.2f", e.improper)});
    cols.push_back({"CMAP", strfmt("%.2f", e.cmap)});
  }
  cols.push_back({"Non-bonded", strfmt("%.2f", nb)});
  for (size_t r = 0; r < e.external.size(); ++r) cols.push_back({strfmt("External %zu", r), strfmt("%.2f", e.external[r])});
  if (nRepulsions_) cols.push_back({"IntermolecularRepulsion", strfmt("%.2f", e.repulsion)});
  if (gb_) cols.push_back({"Implicit", strfmt("%.2f", e.implicit)});
  cols.push_back({"Potential", strfmt("%.2f", pot)});
  cols.push_back({"Kinetic", strfmt("%.2f", ke)});
  cols.push_back({"Total", strfmt("%.2f", pot + ke)});
  for (int r = 0; restraints_ && r < restraints_->count(); ++r)
    // ACEMD 4 sets k(s) before the step s -> s + 1, so the row of step s shows k(s - 1)
    cols.push_back({strfmt("k%d", r), strfmt("%.2f", restraints_->k_at(r, step > 0 ? step - 1 : 0))});
  static const std::pair<const char*, const char*> shortNames[] = {
      {"Time (ns)", "Time"}, {"Progress (%)", "Compl"}, {"Mean speed (ns/day)", "Mean Sp"},
      {"Current speed (ns/day)", "Curr Sp"}, {"Remaining time", "ETA"}, {"Temperature (K)", "Temp"},
      {"Volume (A^3)", "Volume"}, {"Density (g/cm^3)", "Dens"}};
  auto width = [](const std::string& k) {
    if (k == "Step" || k == "Volume (A^3)") return 10;
    if (k == "Remaining time") return 9;
    if (k.size() <= 3 && k[0] == 'k') return 6;
    if (k == "Completion date") return 15;
    if (k == "Temperature (K)") return 7;
    if (k == "Density (g/cm^3)") return 6;
    if (k == "Time (ns)" || k == "Mean speed (ns/day)" || k == "Current speed (ns/day)") return 8;
    if (k == "Progress (%)") return 5;
    return 11;
  };
  if (!logHeaderDone_) {
    std::string h;
    for (auto& [k, v] : cols) {
      std::string name = k;
      for (auto& [a, b] : shortNames)
        if (k == a) name = b;
      h += strfmt("%*s ", width(k), name.c_str());
    }
    log_printf("%s\n", h.c_str());
    logHeaderDone_ = true;
  }
  std::string row, csv;
  for (size_t i = 0; i < cols.size(); ++i) {
    row += strfmt("%*s ", width(cols[i].first), cols[i].second.c_str());
    csv += (i ? "," : "") + cols[i].second;
  }
  log_printf("%s\n", row.c_str());
  if (csv_) {
    std::fprintf(csv_, "%s\n", csv.c_str());
    std::fflush(csv_);
  }
}

// Potential energy at the current positions, with forces (full rehash). As ACEMD 4's minimiser, constraints are
// ignored (all bonded terms are on while minimising).
double Simulation::minimizer_energy() {
  update_vsites(stream_);
  nonbonded_->update(pos_.data(), true, stream_);
  compute_forces(true);
  return download_energies().potential();
}

// Bracketing + golden-section line search (ACEMD's cgmin): minimise along cgDir_ from cgInit_.
// On return pos_/force_ hold the most recent evaluation, *a its factor and *u its energy.
int Simulation::line_search(double dis, double tol, long maxEval, double* a, double* u) {
  const double tau = 0.618033988749895;
  long nEval = 0;
  auto eval = [&](double x) {
    if (++nEval == maxEval) log_printf("#    CG:search reached %ld force evaluations\n", maxEval);
    cg_set_pos_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(n_, pos_.data(), cgInit_.data(),
                                                                          cgDir_.data(), (float)x);
    return minimizer_energy();
  };
  reduce_.zero(stream_);
  cg_norms_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(n_, cgDir_.data(), reduce_.data());
  std::vector<double> r;
  reduce_.download(r, stream_);
  double smax = std::sqrt(r[1]);
  double amin = 0.0, amax = dis / smax, delta = amax - amin;
  double a1 = amin + (1 - tau) * delta, a2 = amin + tau * delta;
  double uAmin = *u, uAmax, uA1, uA2;
  bool bracketed = delta * smax <= tol;
  uAmax = eval(amax);
  uA1 = eval(a1);
  uA2 = eval(a2);
  *a = a2;
  *u = uA2;
  while (!bracketed && nEval < maxEval) {
    if (uA1 >= uAmin) {  // shrink to [amin, a1]
      amax = a1; uAmax = uA1;
      delta = amax - amin;
      a1 = amin + (1 - tau) * delta;
      a2 = amin + tau * delta;
      uA1 = eval(a1);
      uA2 = eval(a2);
      bracketed = delta * smax <= tol;
      *a = a2; *u = uA2;
    } else if (uA2 >= uAmin) {  // shrink to [amin, a2]
      amax = a2; uAmax = uA2;
      a2 = a1; uA2 = uA1;
      delta = amax - amin;
      a1 = amin + (1 - tau) * delta;
      uA1 = eval(a1);
      bracketed = delta * smax <= tol;
      *a = a1; *u = uA1;
    } else if (uAmax < uA1 && uAmax < uA2) {  // shift to [a2, a2 + delta]
      amin = a2; uAmin = uA2;
      a1 = amax; uA1 = uAmax;
      amax = amin + delta;
      a2 = amin + tau * delta;
      uAmax = eval(amax);
      uA2 = eval(a2);
    } else {
      bracketed = true;  // unimodal: continue with golden section
    }
  }
  while (delta * smax > tol && nEval < maxEval) {  // golden-section search
    if (uA1 > uA2) {
      amin = a1; uAmin = uA1;
      delta = amax - amin;
      a1 = a2; uA1 = uA2;
      a2 = amin + tau * delta;
      uA2 = eval(a2);
      *a = a2; *u = uA2;
    } else {
      amax = a2; uAmax = uA2;
      delta = amax - amin;
      a2 = a1; uA2 = uA1;
      a1 = amin + (1 - tau) * delta;
      uA1 = eval(a1);
      *a = a1; *u = uA1;
    }
  }
  (void)uAmax;
  if (std::getenv("ACEMD_CG_DEBUG"))
    log_printf("#    CG:line search a=%.6g u=%.4f evals=%ld smax=%.4g\n", *a, *u, nEval, smax);
  return 0;
}

// ACEMD 4's minimiser (acemd/minimizer.py): Fletcher-Reeves conjugate gradient with a bracketing golden-section line
// search, without constraints, `minimize` - 1 iterations, no early stop. One row per iteration (step, potential,
// largest force component) in $MINIMIZATION_CSV_OUT.
void Simulation::minimize(long steps) {
  if (pos_lo()) posLo_.zero(stream_);  // the minimiser moves the float positions only
  log_printf("#    CG:Running conjugate gradient minimization (CGMIN) for %ld steps...\n", steps);
  struct Swap {  // the full bonded set while minimising (ACEMD 4)
    std::unique_ptr<BondedForces>& a; std::unique_ptr<BondedForces>& b;
    Swap(std::unique_ptr<BondedForces>& x, std::unique_ptr<BondedForces>& y) : a(x), b(y) { if (b) std::swap(a, b); }
    ~Swap() { if (b) std::swap(a, b); }
  } swapBonded(bonded_, bondedFull_);
  cgDir_.resize(n_);
  cgInit_.resize(n_);
  CUDA_CHECK(cudaMemcpyAsync(cgInit_.data(), pos_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
  auto fdotf = [&]() {
    reduce_.zero(stream_);
    cg_norms_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(n_, force_.data(), reduce_.data());
    std::vector<double> r;
    reduce_.download(r, stream_);
    return r[0];
  };
  double u = minimizer_energy();
  log_printf("#    CG:initial potential energy %.4f kcal/mol\n", u);
  std::FILE* csv = nullptr;
  auto maxForce = [&]() {
    std::vector<float4> f;
    force_.download(f, stream_);
    double m = 0;
    for (const auto& v : f) m = std::max({m, (double)std::fabs(v.x), (double)std::fabs(v.y), (double)std::fabs(v.z)});
    return m;
  };
  if (const char* path = std::getenv("MINIMIZATION_CSV_OUT")) {
    if (!(csv = std::fopen(out(path).c_str(), "w"))) fail("cannot write '%s'", path);
    std::fprintf(csv, "Step,Potential,Max Force Comp\n0,%.10f,%.10f\n", u, maxForce());
  }
  steps -= 1;
  CUDA_CHECK(cudaMemcpyAsync(cgDir_.data(), force_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
  double fdf = fdotf();
  log_printf("#     Step\t      Bond\t     Angle\t     Dihed\t      Elec\t       VDW\t        PE\n");
  for (long n = 0; n < steps; ++n) {
    CUDA_CHECK(cudaMemcpyAsync(cgInit_.data(), pos_.data(), sizeof(float4) * n_, cudaMemcpyDeviceToDevice, stream_));
    double a;
    line_search(kMinDisplacement, kMinTolerance, kMinMaxEvaluations, &a, &u);
    double oldFdf = fdf;
    fdf = fdotf();
    if (csv) std::fprintf(csv, "%ld,%.10f,%.10f\n", n + 1, u, maxForce());
    double beta = fdf / oldFdf;
    cg_new_dir_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(n_, cgDir_.data(), force_.data(),
                                                                          (float)beta);
    report_minimizer(n, download_energies());  // energies of the last evaluation
  }
  if (csv) std::fclose(csv);
  CUDA_CHECK_LAUNCH();
  check_constraints();
}

// The MD loop in the order of ACEMD 2 (deven/deven.cpp).
// ACEMD_DEBUG_SYNC: after each step/graph, synchronise, report a pending CUDA error and scan the state for
// non-finite or runaway values (which buffer goes bad first).
void Simulation::debug_check(long step, const char* what) {
  const cudaError_t e = cudaStreamSynchronize(stream_);
  if (e != cudaSuccess) fail("debug: CUDA error after %s step %ld: %s", what, step, cudaGetErrorString(e));
  auto scan4 = [&](DeviceBuffer<float4>& b, const char* name, float limit) {
    std::vector<float4> h; b.download(h, stream_);
    for (size_t i = 0; i < h.size(); ++i) {
      const float4 v = h[i];
      if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) || std::fabs(v.x) > limit ||
          std::fabs(v.y) > limit || std::fabs(v.z) > limit) {
        log_printf("# debug: %s step %ld: %s[%zu] = %g %g %g\n", what, step, name, i, v.x, v.y, v.z);
        return true;
      }
    }
    return false;
  };
  auto scan3 = [&](DeviceBuffer<float3>& b, const char* name, float limit) {
    std::vector<float3> h; b.download(h, stream_);
    const float* f = reinterpret_cast<const float*>(h.data());
    for (size_t i = 0; i < 3 * h.size(); ++i)
      if (!std::isfinite(f[i]) || std::fabs(f[i]) > limit) {
        log_printf("# debug: %s step %ld: %s float[%zu] = %g\n", what, step, name, i, f[i]);
        return true;
      }
    return false;
  };
  const float L = (float)std::max({boxDims_[0], boxDims_[1], boxDims_[2]});
  bool bad = scan4(pos_, "pos", 3 * L);
  bad |= scan4(force_, "force_total", 1e5f);
  if (forcePme_.size()) bad |= scan3(forcePme_, "forcePme", 1e5f);
  bad |= scan3(forceNb_, "forceNb", 1e5f);
  if (bad) fail("debug: bad state after %s step %ld", what, step);
}

void Simulation::run() {
  if (cfg_.minimize > 0) {
    minimize(cfg_.minimize);
    write_namdbin(out("minimized.coor"), download_positions(true));
  }
  const long start = startStep_;
  if (cfg_.run <= start && !(cfg_.stepzero && start == 0)) {
    write_restart(start);
    currentStep_ = start;
    return;
  }
  {
    // As ACEMD 4: outputs are appended to only when a run actually continues from restart.chk; otherwise (no
    // `restart`, or `restart` without a checkpoint) previous outputs are backed up
    const bool append = resumedFromCheckpoint_;
    const long p = cfg_.trajectoryperiod;
    if (!append) for (auto* f : {"output.csv", cfg_.trajectoryfile.c_str(), cfg_.trajvelocityfile.c_str(),
                                 cfg_.trajforcefile.c_str()}) if (*f) backup_file(out(f));
    const bool newCsv = !file_exists(out("output.csv"));
    csv_ = std::fopen(out("output.csv").c_str(), newCsv ? "w" : "a");
    if (!csv_) fail("cannot write output.csv");
    if (newCsv) {
      std::string h = "Step,Time (ns),Progress (%),Mean speed (ns/day),Current speed (ns/day),Remaining time,"
                      "Completion date,Temperature (K),Volume (A^3),Density (g/cm^3),Bond,Angle";
      h += top_.charmm ? ",Urey-Bradley,Dihedral,Improper,CMAP,Non-bonded" : ",Dihedral,Non-bonded";
      for (int r = 0; r < nRestraints_; ++r) h += strfmt(",External %d", r);
      if (nRepulsions_) h += ",IntermolecularRepulsion";
      if (gb_) h += ",Implicit";
      h += ",Potential,Kinetic,Total";
      for (int r = 0; r < nRestraints_; ++r) h += strfmt(",k%d", r);
      std::fprintf(csv_, "%s\n", h.c_str());
    }
    auto open = [&](const std::string& f) -> std::unique_ptr<TrajectoryWriter> {
      if (f.empty()) return nullptr;
      return open_trajectory(out(f), n_, p, p, cfg_.timestep, append && file_exists(out(f)));
    };
    traj_ = open(cfg_.trajectoryfile);
    trajVel_ = open(cfg_.trajvelocityfile);
    trajForce_ = open(cfg_.trajforcefile);
    log_printf("# Running steps %ld to %ld; log, trajectory and restart.chk every %ld steps\n", start + 1, cfg_.run, p);
  }
  wallStart_ = wallLast_ = wall_seconds();
  stepStartTiming_ = stepLast_ = start;
  // Langevin random numbers and restraint k(step) are keyed on the absolute step (continuing from restart.chk)
  integrator_->set_step((uint64_t)start + 1, stream_);
  compute_forces(true);
  if (velocitiesFromTemperature_ && start == 0 && integrator_->middle()) {
    half_step_back_kernel<<<blocks_for(n_, 256), 256, 0, stream_>>>(n_, vel_.data(), force_.data(),
                                                                    float(0.5 * cfg_.timestep / kAkmaFs));
    CUDA_CHECK_LAUNCH();
    if (constraints_) constraints_->velocities(pos_.data(), vel_.data(), stream_);
  }
  if (const char* path = std::getenv("ACEMD_DUMP_FORCES")) {  // step-0 total forces, n x float4, for accuracy tests
    if (std::getenv("ACEMD_DUMP_FORCES_ONLY")) compute_forces(false);
    std::vector<float4> f;
    force_.download(f, stream_);
    std::FILE* fp = std::fopen(out(path).c_str(), "wb");
    if (!fp) fail("cannot write %s", path);
    std::fwrite(f.data(), sizeof(float4), f.size(), fp);
    std::fclose(fp);
  }
  if (cfg_.stepzero && start == 0) {
    report_acemd4(0, download_energies(), integrator_->kinetic_energy(vel_.data(), stream_));
    write_trajectories(0);
  }

  using clock = std::chrono::steady_clock;
  auto t0 = clock::now();
  // One MD step in ACEMD 2's order. Ordinary steps (no energies, no coordinate wrap) are
  // captured once per PME phase as a CUDA graph and replayed.
  // exactVel: materialize constrained, zero-COM velocities when they are observed.
  // Between observations keep the translational mode: uniform Langevin damping and all
  // forces/constraints depend only on relative coordinates, so internal dynamics are unchanged
  // in exact arithmetic. Mesh-phase and floating-point errors are documented in LOG.md.
  const char* preclear = std::getenv("ACEMD_EARLY_FORCE_NODES");
  // An owner kernel reads atom-order positions only. If chosen, launch it
  // as soon as constraints finish, before the cell order needed by pairs.
  const int requested = preclear ? std::atoi(preclear) : (esp_.bcc ? (bonded_->fuses_corrections() ? 7 : 3) : 0);
  if (requested < 0 || requested > 7) fail("ACEMD_EARLY_FORCE_NODES must be 0..7");
  const int eligible = requested & ((pme_ && pme_->needs_grid_clear()) ? 7 : 6);
  const char* guardedOpt = std::getenv("ACEMD_EARLY_SPREAD");
  const int guarded = guardedOpt ? std::atoi(guardedOpt) : 1;
  if (guarded < 0 || guarded > 2) fail("ACEMD_EARLY_SPREAD must be 0..2");
  // The cell grid can be rebuilt by the barostat (a new Nonbonded object): anything taken from nonbonded_ must be
  // fetched again after a rebuild, not cached across steps.
  bool guardedEligible = guarded && (eligible & 1) && pme_ &&
                         pme_->supports_guarded_spread(nonbonded_->cells(), box_);
  const bool guardedStreams = guardedEligible;  // the late-mesh stream exists only if eligible at the start
  if (guardedEligible && guarded == 2) {
    int low, high;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
    CUDA_CHECK(cudaStreamCreateWithPriority(&lateMeshStream_, cudaStreamNonBlocking, high));
    CUDA_CHECK(cudaEventCreateWithFlags(&gridZeroJoin_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&lateMeshJoin_, cudaEventDisableTiming));
  }
  // The specialization uses the same M-SHAKE and Langevin random stream, but
  // folds out code for mixed precision, SETTLE and the unthermostatted integrator.
  // Keep untested pathways on the generic drift.
  const bool specializeMiddle = esp_.bcc && !box_.tri && !nonbonded_->small() && !cfg_.barostat &&
      !cfg_.deterministic && !cfg_.ljpme && !cfg_.fastmode && !disp_ &&
      !gb_ && !restraints_ && !nRepulsions_ && !forceExt_.size() && !vsiteAtom_.size() && !top_.charmm && !resumedFromCheckpoint_;
  auto stepBody = [&](long step, bool energyStep, bool wrapStep, bool exactVel) {
    int* const rebuildFlag = nonbonded_->rebuild_flag();  // the current Nonbonded's (the barostat may replace it)
    // Force/mesh scratch from the preceding step is now dead; clear it on
    // independent streams while the new positions are being computed.
    int active = energyStep ? 0 : eligible;
    const bool earlySpread = guardedEligible && (active & 1) && !wrapStep && !exactVel;
    if (earlySpread) active |= 8;
    if (active & 1) {
      CUDA_CHECK(cudaEventRecord(pmeFork_, stream_));
      CUDA_CHECK(cudaStreamWaitEvent(pmeStream_, pmeFork_, 0));
      pme_->clear_grid(pmeStream_);
      if (earlySpread && guarded == 2) CUDA_CHECK(cudaEventRecord(gridZeroJoin_, pmeStream_));
    }
    if (active & 2) {
      CUDA_CHECK(cudaEventRecord(bondFork_, stream_));
      CUDA_CHECK(cudaStreamWaitEvent(bondStream_, bondFork_, 0));
      forceNb_.zero(bondStream_);
      CUDA_CHECK(cudaEventRecord(nbZeroJoin_, bondStream_));
    }
    // 1. kick + drift, constrain positions
    if (constraints_ && (pos_lo() || !std::getenv("ACEMD_UNFUSED_DRIFT"))) {
      constraints_->kick_drift(pos_.data(), pos_lo(), vel_.data(), force_.data(), integrator_->step_data(), stream_, rebuildFlag,
                               integrator_->middle_params(), specializeMiddle);
    } else {
      integrator_->kick_drift(pos_.data(), posOld_.data(), vel_.data(), force_.data(), stream_, rebuildFlag, pos_lo());
      if (constraints_) constraints_->positions(pos_.data(), posOld_.data(), vel_.data(), stream_);
    }
    update_vsites(stream_);
    // LJ-PME dispersion mesh: it needs only the drifted positions, so start it now (off the critical path).
    // Energy steps start it in compute_forces, after the energy accumulators are cleared.
    if (disp_ && !energyStep) { launch_dispersion(false); dispLaunched_ = true; }
    // 2. cells: update, or rehash + bpairs (decided on the device)
    if (wrapStep) wrap_coordinates();
    // Bonded terms only read the constrained physical positions, not cells.
    if (active & 4) {
      CUDA_CHECK(cudaEventRecord(bondFork_, stream_));
      CUDA_CHECK(cudaStreamWaitEvent(bondStream_, bondFork_, 0));
      bonded_->compute(pos_.data(), box_, energy_.data(), false, bondStream_,
                       bonded_->fuses_corrections() ? nonbonded_->sparse_correction_view() : BccCorrectionsView{});
      launch_restraints(false, bondStream_);
      CUDA_CHECK(cudaEventRecord(bondJoin_, bondStream_));
    }
    const float driftDt = float(cfg_.timestep/kAkmaFs);
    if (earlySpread) {
      nonbonded_->update_displacement(pos_.data(), false, stream_, true);
      CUDA_CHECK(cudaEventRecord(pmeFork_, stream_));
      CUDA_CHECK(cudaStreamWaitEvent(pmeStream_, pmeFork_, 0));
      pme_->guarded_spread(nonbonded_->cells(), box_, pmeStream_, rebuildFlag, false);
      nonbonded_->update_order(pos_.data(), false, stream_, false, vel_.data(), driftDt);
      CUDA_CHECK(cudaEventRecord(pmeFork_, stream_));
      cudaStream_t late = guarded == 2 ? lateMeshStream_ : pmeStream_;
      if (guarded == 2) CUDA_CHECK(cudaStreamWaitEvent(late, gridZeroJoin_, 0));
      CUDA_CHECK(cudaStreamWaitEvent(late, pmeFork_, 0));
      pme_->guarded_spread(nonbonded_->cells(), box_, late, rebuildFlag, true);
      if (guarded == 2) {
        CUDA_CHECK(cudaEventRecord(lateMeshJoin_, late));
        CUDA_CHECK(cudaStreamWaitEvent(pmeStream_, lateMeshJoin_, 0));
      }
    } else {
      nonbonded_->update(pos_.data(), wrapStep, stream_, false, true, vel_.data(), driftDt);
    }
    // 3. forces (the pieces; the kick sums them); the pair list is (re)built in there
    ForceParts fp = compute_forces(energyStep, false, true, active);
    // 4. second half kick (Langevin or plain) + force sum, constrain observed velocities
    if (integrator_->middle()) integrator_->middle_finish(fp, stream_);
    else integrator_->kick(vel_.data(), fp, stream_);
    // A final velocity projection is an impulse along the current constraint gradients.
    // The next position projection uses these as its old gradients and absorbs the impulse
    // exactly.  Only materialize tangent full-time velocities when they are observed.
    if (constraints_ && exactVel) constraints_->velocities(pos_.data(), vel_.data(), stream_);
    // 5. Remove the translational velocity only when reporting/writing the physical state.
    if (exactVel) integrator_->remove_com_motion(vel_.data(), stream_);
  };
  cudaGraphExec_t graph1 = nullptr, graphBatch = nullptr;  // one step; `batch` steps
  const bool useGraphs = std::getenv("ACEMD_NO_GRAPHS") == nullptr;
  const char* batchOpt = std::getenv("ACEMD_GRAPH_BATCH");
  const bool alignedBarostatBatch = !batchOpt && cfg_.barostat && esp_.bcc &&
                                    !forceExt_.size() && !top_.charmm && !cfg_.deterministic;
  // Two batches cover the 24 ordinary steps between barostat attempts.
  const int batch = batchOpt ? std::atoi(batchOpt) : alignedBarostatBatch ? (kBarostatFreq - 1) / 2 : esp_.bcc ? 16 : 1;
  if (batch < 1 || batch > 32) fail("ACEMD_GRAPH_BATCH must be 1..32");
  const long period = cfg_.trajectoryperiod;  // energies, trajectories and restart.chk
  const auto available = [&](long step) {
    long n = cfg_.run - step; // last step's observable state must be materialized
    const auto until = [&](long f) { return (f-(step%f))%f; };
    n = std::min({n,until(period),until(kCoordWrapFreq)});
    if (cfg_.barostat) n = std::min(n,until(kBarostatFreq));
    return n;
  };
  // Captured graphs hold the box and object pointers: drop them after a box change
  // (re-captured and updated in place when next used; re-instantiated only if the update is refused)
  char graph1Stale = 0, graphBatchStale = 0;
  auto drop_graphs = [&]() { graph1Stale = graphBatchStale = 1; };
  // At most two graph launches in flight: with three or more queued launches of the same executable, runs crashed
  // intermittently with cudaErrorIllegalAddress (more often with other processes on the GPU); a stream sync after
  // every launch or a depth of 2 never did, and depth 2 costs nothing measurable. ACEMD_GRAPH_DEPTH=0: unbounded.
  const char* depthOpt = std::getenv("ACEMD_GRAPH_DEPTH");
  const int graphDepth = depthOpt ? std::atoi(depthOpt) : 2;
  std::vector<cudaEvent_t> depthEvents(std::max(graphDepth, 0));
  for (auto& ev : depthEvents) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  unsigned long long launchCount = 0;
  const bool debugSync = std::getenv("ACEMD_DEBUG_SYNC") != nullptr;  // sync + scan state after every launch
  const char debugMode = debugSync ? std::getenv("ACEMD_DEBUG_SYNC")[0] : 0;  // 'e': device sync after eager steps only
  const char* schedule = std::getenv("ACEMD_GRAPH_SCHEDULE");
  const bool useNodePriorities = schedule ? std::atoi(schedule) != 0 : esp_.bcc;
  const unsigned long long graphFlags = useNodePriorities ? cudaGraphInstantiateFlagUseNodePriority : 0;

  for (long step = start + 1; step <= cfg_.run; ++step) {
    bool wrapStep = step % kCoordWrapFreq == 0;
    bool energyStep = step % period == 0 || step == cfg_.run;
    const bool baroStep = cfg_.barostat && step % kBarostatFreq == 0;
    // velocities used after this step (energies, trajectory, restart): remove the COM motion now
    const bool exactVel = energyStep;
    if (useGraphs && !wrapStep && !exactVel && !baroStep) {
      const bool grouped=batch>1 && useGraphs && available(step)>=batch;
      const int nSteps=grouped?batch:1;
      cudaGraphExec_t& g=grouped?graphBatch:graph1;
      char& stale=grouped?graphBatchStale:graph1Stale;
      if (!g || stale) {
        cudaGraph_t graph;
        const bool repeatStep = grouped && alignedBarostatBatch;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        const int stepsToCapture = repeatStep ? 1 : nSteps;
        for (int k=0;k<stepsToCapture;++k) stepBody(step+k, false, false, false);
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        if (repeatStep) {
          // Ordinary steps use the device step counter. Capture one step's box and buffer parameters,
          // then chain copies of that step instead of capturing every launch after each box change.
          cudaGraph_t single = graph;
          CUDA_CHECK(cudaGraphCreate(&graph, 0));
          cudaGraphNode_t previous = nullptr;
          for (int k = 0; k < nSteps; ++k) {
            cudaGraphNode_t child;
            CUDA_CHECK(cudaGraphAddChildGraphNode(&child, graph, previous ? &previous : nullptr, previous ? 1 : 0, single));
            previous = child;
          }
          CUDA_CHECK(cudaGraphDestroy(single));
        }
        if (g) {
          cudaGraphExecUpdateResultInfo info;
          if (cudaGraphExecUpdate(g, graph, &info) != cudaSuccess) {
            cudaGetLastError();
            CUDA_CHECK(cudaGraphExecDestroy(g));
            g = nullptr;
          }
        }
        // BCC's wider FFT blocks would otherwise wait for several direct-space
        // CTA waves despite being on the high-priority reciprocal stream.
        if (!g) CUDA_CHECK(cudaGraphInstantiate(&g, graph, graphFlags));
        CUDA_CHECK(cudaGraphDestroy(graph));
        stale = 0;
      }
      if (graphDepth > 0) {  // bound how far the host runs ahead of the GPU
        cudaEvent_t& ev = depthEvents[launchCount % graphDepth];
        if (launchCount >= (unsigned long long)graphDepth) CUDA_CHECK(cudaEventSynchronize(ev));
        CUDA_CHECK(cudaGraphLaunch(g, stream_));
        CUDA_CHECK(cudaEventRecord(ev, stream_));
        ++launchCount;
      } else {
        CUDA_CHECK(cudaGraphLaunch(g, stream_));
      }
      if (debugSync && debugMode == 'g') CUDA_CHECK(cudaStreamSynchronize(stream_));
      else if (debugSync && debugMode != 'e') debug_check(step + nSteps - 1, "graph");
      // No observation or periodic wrap lies inside this verified span.
      if (grouped) { step += nSteps-1; continue; }
    } else {
      stepBody(step, energyStep || baroStep, wrapStep, exactVel);
      if (debugSync && debugMode == 'e') CUDA_CHECK(cudaDeviceSynchronize());
      else if (debugSync) debug_check(step, "eager");
    }

    if (energyStep) {
      nonbonded_->check(stream_);
      check_constraints();
      Energies e = download_energies();
      const double ke = integrator_->kinetic_energy(vel_.data(), stream_);
      if (step % period == 0) {
        report_acemd4(step, e, ke);
        write_trajectories(step);
        write_checkpoint(step);
      }
    }
    if (baroStep && barostat_move(step, download_energies().potential())) {
      drop_graphs();
      guardedEligible = guardedStreams && pme_->supports_guarded_spread(nonbonded_->cells(), box_);
    }
  }
  if (cfg_.barostat)
    log_printf("# Barostat: %ld of %ld moves accepted; box %.4f x %.4f x %.4f A\n", baroTotalAccepted_,
                baroTotalAttempts_, boxDims_[0], boxDims_[1], boxDims_[2]);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  double total = std::chrono::duration<double>(clock::now() - t0).count();
  for (auto g : {graph1, graphBatch})
    if (g) cudaGraphExecDestroy(g);
  for (auto ev : depthEvents) cudaEventDestroy(ev);
  nonbonded_->check(stream_);
  const long ran = cfg_.run - start;
  if (ran > 0) {
    log_printf("# Time per step (avg over %ld steps): %.4f ms\n", ran, total / ran * 1e3);
    log_printf("# Nanoseconds per day: %.2f\n", ran * cfg_.timestep * 1e-6 / total * 86400.0);
  }
  log_printf("# Cell rehash + bpairs builds: %ld\n", nonbonded_->builds());
  write_restart(cfg_.run);
  currentStep_ = cfg_.run;
  if (csv_) { std::fclose(csv_); csv_ = nullptr; }
  log_printf("# Simulation completed: output.coor, output.vel, output.xsc written\n");
}

}  // namespace acemd
