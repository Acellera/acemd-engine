#include "bonded.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <array>

#include "fixed_point.cuh"

namespace acemd {
namespace {

constexpr int kThreads = 128;

// Each term adds its forces to the atoms' bonded force with float atomics (one entry per atom).
// ACEMD wrote one slot per (term, atom) and summed the slots per atom; for protein atoms with up
// to ~70 slots that summation was a long serial chain of loads (measured: most of the Langevin
// kernel's time).
// n < 0: deterministic mode, `combined` is the 64-bit fixed-point buffer of -n atoms
__device__ __forceinline__ void put(float3* combined, int n, int atom, float3 F) {
  if (n < 0) {
    unsigned long long* q = reinterpret_cast<unsigned long long*>(combined);
    n = -n;
    det_add(q+atom, F.x);
    det_add(q+n+atom, F.y);
    det_add(q+2*n+atom, F.z);
    return;
  }
  float* p=reinterpret_cast<float*>(combined);
  atomicAdd(p+atom, F.x);
  atomicAdd(p+n+atom, F.y);
  atomicAdd(p+2*n+atom, F.z);
}

template<bool MayUseFixedPoint>
__device__ __forceinline__ void put_term(float3* combined, int n, int first, int atom, float3 F) {
  if constexpr (MayUseFixedPoint) {
    put(combined, n, atom, F);
  } else {
    // All participating lanes with this atom contribute before one lane writes.
    const unsigned peers = __match_any_sync(__activemask(), atom);
    if (peers & (peers - 1)) {
      const int leader = __ffs(peers) - 1;
      float3 sum = make_float3(0.f, 0.f, 0.f);
      for (unsigned lanes = peers; lanes; lanes &= lanes - 1) {
        const int lane = __ffs(lanes) - 1;
        sum.x += __shfl_sync(peers, F.x, lane);
        sum.y += __shfl_sync(peers, F.y, lane);
        sum.z += __shfl_sync(peers, F.z, lane);
      }
      if ((threadIdx.x & 31) != leader) return;
      F = sum;
    }
    float* f = reinterpret_cast<float*>(combined);
    const int a = atom - first;
    atomicAdd(f + a, F.x);
    atomicAdd(f + n + a, F.y);
    atomicAdd(f + 2 * n + a, F.z);
  }
}

template<bool MayUseFixedPoint, bool MaybeTriclinic>
__device__ __forceinline__ float bond_term(int t, const int2* __restrict__ atoms,
                                           const float2* __restrict__ prm, const float4* __restrict__ pos, Box box,
                                           float3* combined, int n, int first) {
  float e;
  {
    int2 a = atoms[t];
    float2 p = prm[t];
    float3 d = min_image<MaybeTriclinic>(sub(pos[a.x], pos[a.y]), box);
    float r = sqrtf(dot(d, d));
    float dr = r - p.y;
    float3 F = scale(d, -2.0f * p.x * dr / r);
    put_term<MayUseFixedPoint>(combined, n, first, a.x, F);
    put_term<MayUseFixedPoint>(combined, n, first, a.y, scale(F, -1.0f));
    e = p.x * dr * dr;
  }
  return e;
}

template<bool MayUseFixedPoint, bool MaybeTriclinic>
__device__ __forceinline__ float angle_term(int t, const int4* __restrict__ atoms,
                                            const float2* __restrict__ prm, const float4* __restrict__ pos, Box box,
                                            float3* combined, int n, int first) {
  float e;
  {
    int4 a = atoms[t];
    float2 p = prm[t];
    float4 pj = pos[a.y];
    float3 rij = min_image<MaybeTriclinic>(sub(pos[a.x], pj), box);
    float3 rkj = min_image<MaybeTriclinic>(sub(pos[a.z], pj), box);
    float inv_ij = rsqrtf(dot(rij, rij)), inv_kj = rsqrtf(dot(rkj, rkj));
    float c = fminf(fmaxf(dot(rij, rkj) * inv_ij * inv_kj, -1.0f), 1.0f);
    float theta = acosf(c);
    float dth = theta - p.y;
    float pref = 2.0f * p.x * dth / fmaxf(sqrtf(1.0f - c * c), 1e-4f);
    float3 Fi = make_float3(pref * (rkj.x * inv_ij * inv_kj - c * rij.x * inv_ij * inv_ij),
                            pref * (rkj.y * inv_ij * inv_kj - c * rij.y * inv_ij * inv_ij),
                            pref * (rkj.z * inv_ij * inv_kj - c * rij.z * inv_ij * inv_ij));
    float3 Fk = make_float3(pref * (rij.x * inv_ij * inv_kj - c * rkj.x * inv_kj * inv_kj),
                            pref * (rij.y * inv_ij * inv_kj - c * rkj.y * inv_kj * inv_kj),
                            pref * (rij.z * inv_ij * inv_kj - c * rkj.z * inv_kj * inv_kj));
    put_term<MayUseFixedPoint>(combined, n, first, a.x, Fi);
    put_term<MayUseFixedPoint>(combined, n, first, a.z, Fk);
    put_term<MayUseFixedPoint>(combined, n, first, a.y, make_float3(-Fi.x - Fk.x, -Fi.y - Fk.y, -Fi.z - Fk.z));
    e = p.x * dth * dth;
  }
  return e;
}

template<bool MayUseFixedPoint, bool MaybeTriclinic>
__device__ __forceinline__ float dihedral_term(int t, const int4* __restrict__ atoms,
                                               const float4* __restrict__ prm,
                                               const int2* __restrict__ ranges, const float4* __restrict__ pos, Box box, float3* combined, int n, int first) {
  float e;
  {
    int4 a = atoms[t];
    float4 pj = pos[a.y], pk = pos[a.z];
    float3 rij = min_image<MaybeTriclinic>(sub(pos[a.x], pj), box);
    float3 rkj = min_image<MaybeTriclinic>(sub(pk, pj), box);
    float3 rkl = min_image<MaybeTriclinic>(sub(pk, pos[a.w]), box);
    float3 mm = cross(rij, rkj), nn = cross(rkj, rkl);
    float m2 = dot(mm, mm), n2 = dot(nn, nn), kj2 = dot(rkj, rkj);
    float nrkj = sqrtf(kj2);
    // Integer-period torsions can be evaluated directly on the unit circle, avoiding
    // atan2 followed by sin/cos. The host stores cos(phase), sin(phase) in y,w.
    const float invmn = rsqrtf(m2 * n2);
    const float cp = dot(mm, nn) * invmn;
    const float sp = nrkj * dot(rij, nn) * invmn;
    float dEdphi = 0.0f;
    e = 0.0f;
    const int2 rg = ranges[t];
    for (int t = rg.x; t < rg.y; ++t) {
      const float4 p = prm[t];
      const int period = (int)p.z;
      float cn = 1.0f, sn = 0.0f;
      for (int k = 0; k < period; ++k) {
        const float nextc = cn * cp - sn * sp;
        sn = sn * cp + cn * sp;
        cn = nextc;
      }
      const float sinarg = sn * p.y - cn * p.w;
      dEdphi -= p.x * p.z * sinarg;
      e += p.x * (1.0f + cn * p.y + sn * p.w);
    }
    // Forces (Blondel & Karplus / GROMACS do_dih_fup)
    float3 fi = scale(mm, -dEdphi * nrkj / m2);
    float3 fl = scale(nn, dEdphi * nrkj / n2);
    float pr = dot(rij, rkj) / kj2, qr = dot(rkl, rkj) / kj2;
    float3 sv = make_float3(pr * fi.x - qr * fl.x, pr * fi.y - qr * fl.y, pr * fi.z - qr * fl.z);
    put_term<MayUseFixedPoint>(combined, n, first, a.x, fi);
    put_term<MayUseFixedPoint>(combined, n, first, a.y, make_float3(sv.x - fi.x, sv.y - fi.y, sv.z - fi.z));
    put_term<MayUseFixedPoint>(combined, n, first, a.z, make_float3(-fl.x - sv.x, -fl.y - sv.y, -fl.z - sv.z));
    put_term<MayUseFixedPoint>(combined, n, first, a.w, fl);
  }
  return e;
}

struct Terms {
  const int2* bondAtoms; const float2* bondPrm;
  const int4* angleAtoms; const float2* anglePrm;
  const int4* dihedAtoms; const float4* dihedPrm; const int2* dihedRanges;
  int nb, na, nd;
};

// All bonded terms in one launch: threads [0,nb) bonds, [nb,nb+na) angles, then dihedrals.
// Warps are aligned to term types so each warp's energy goes to one accumulator.
template<bool E, bool MayUseFixedPoint, bool MaybeTriclinic>
__global__ void bonded_kernel(Terms T, int angleBase, int dihedBase, const float4* __restrict__ pos, Box box,
                              float3* combined, int n, int first, double* energy) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  float e = 0.0f;
  int term = kEBond;
  if (t < angleBase) {
    if (t < T.nb) e = bond_term<MayUseFixedPoint, MaybeTriclinic>(t, T.bondAtoms, T.bondPrm, pos, box, combined, n, first);
  } else if (t < dihedBase) {
    term = kEAngle;
    int k = t - angleBase;
    if (k < T.na) e = angle_term<MayUseFixedPoint, MaybeTriclinic>(k, T.angleAtoms, T.anglePrm, pos, box, combined, n, first);
  } else {
    term = kEDihedral;
    int k = t - dihedBase;
    if (k < T.nd) e = dihedral_term<MayUseFixedPoint, MaybeTriclinic>(k, T.dihedAtoms, T.dihedPrm, T.dihedRanges, pos, box, combined, n, first);
  }
  if (E) warp_add_energy(energy + term, e);
}

// ---------------------------------------------------------------- CHARMM terms
// Torsion angle phi(i, j, k, l) (same convention as dihedral_term) and the force distribution for dE/dphi.
struct Torsion { float3 rij, rkj, rkl, mm, nn; float m2, n2, kj2, nrkj, phi; };

__device__ __forceinline__ Torsion torsion(const float4* __restrict__ pos, int i, int j, int k, int l, const Box& box) {
  Torsion t;
  const float4 pj = pos[j], pk = pos[k];
  t.rij = min_image(sub(pos[i], pj), box);
  t.rkj = min_image(sub(pk, pj), box);
  t.rkl = min_image(sub(pk, pos[l]), box);
  t.mm = cross(t.rij, t.rkj);
  t.nn = cross(t.rkj, t.rkl);
  t.m2 = dot(t.mm, t.mm);
  t.n2 = dot(t.nn, t.nn);
  t.kj2 = dot(t.rkj, t.rkj);
  t.nrkj = sqrtf(t.kj2);
  const float invmn = rsqrtf(t.m2 * t.n2);
  t.phi = atan2f(t.nrkj * dot(t.rij, t.nn) * invmn, dot(t.mm, t.nn) * invmn);
  return t;
}

__device__ __forceinline__ void torsion_force(const Torsion& t, float dEdphi, int i, int j, int k, int l, float3* combined, int n) {
  const float3 fi = scale(t.mm, -dEdphi * t.nrkj / t.m2);
  const float3 fl = scale(t.nn, dEdphi * t.nrkj / t.n2);
  const float pr = dot(t.rij, t.rkj) / t.kj2, qr = dot(t.rkl, t.rkj) / t.kj2;
  const float3 sv = make_float3(pr * fi.x - qr * fl.x, pr * fi.y - qr * fl.y, pr * fi.z - qr * fl.z);
  put(combined, n, i, fi);
  put(combined, n, j, make_float3(sv.x - fi.x, sv.y - fi.y, sv.z - fi.z));
  put(combined, n, k, make_float3(-fl.x - sv.x, -fl.y - sv.y, -fl.z - sv.z));
  put(combined, n, l, fl);
}

struct CharmmTerms {
  const int2* ubAtoms; const float2* ubPrm; int nub;            // k, s0
  const int4* impAtoms; const float2* impPrm; int nimp;         // k, psi0
  const int4* cmapA; const int4* cmapB; const int* cmapMap; int ncmap;
  const float* cmapCoef;  // per map: n*n cells x 16 bicubic coefficients
  const int* cmapSize;    // per map: n
  const int* cmapOffset;  // per map: offset into cmapCoef
};

__device__ __forceinline__ float cmap_energy(const CharmmTerms& T, int map, float phi, float psi, float& dphi, float& dpsi) {
  const int n = T.cmapSize[map];
  const float h = 2.0f * (float)M_PI / n;
  float x = (phi + (float)M_PI) / h, y = (psi + (float)M_PI) / h;
  int i = (int)floorf(x), j = (int)floorf(y);
  const float tx = x - i, ty = y - j;
  i = ((i % n) + n) % n;
  j = ((j % n) + n) % n;
  const float* c = T.cmapCoef + T.cmapOffset[map] + 16 * (i * n + j);
  // e = sum_ab c[a][b] tx^a ty^b (Horner in tx over g_a = sum_b c[a][b] ty^b), and its tx, ty derivatives
  float e = 0.f, dx = 0.f, dy = 0.f;
  for (int a = 3; a >= 0; --a) {
    const float* r = c + 4 * a;
    const float g = ((r[3] * ty + r[2]) * ty + r[1]) * ty + r[0];
    const float gy = (3.f * r[3] * ty + 2.f * r[2]) * ty + r[1];
    e = e * tx + g;
    dy = dy * tx + gy;
    if (a > 0) dx = dx * tx + a * g;
  }
  dphi = dx / h;
  dpsi = dy / h;
  return e;
}

template <bool E>
__global__ void charmm_kernel(CharmmTerms T, int impBase, int cmapBase, int end, const float4* __restrict__ pos, Box box,
                              float3* combined, int n, double* energy) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  float e = 0.0f;
  int term = kEUreyBradley;
  if (t < impBase) {
    if (t < T.nub) {
      const int2 a = T.ubAtoms[t];
      const float2 p = T.ubPrm[t];
      const float3 d = min_image(sub(pos[a.x], pos[a.y]), box);
      const float r = sqrtf(dot(d, d)), dr = r - p.y;
      const float3 F = scale(d, -2.0f * p.x * dr / r);
      put(combined, n, a.x, F);
      put(combined, n, a.y, scale(F, -1.0f));
      e = p.x * dr * dr;
    }
  } else if (t < cmapBase) {
    term = kEImproper;
    const int k = t - impBase;
    if (k < T.nimp) {
      const int4 a = T.impAtoms[k];
      const float2 p = T.impPrm[k];
      const Torsion tr = torsion(pos, a.x, a.y, a.z, a.w, box);
      float d = tr.phi - p.y;
      d -= 2.0f * (float)M_PI * rintf(d * (0.5f / (float)M_PI));
      e = p.x * d * d;
      torsion_force(tr, 2.0f * p.x * d, a.x, a.y, a.z, a.w, combined, n);
    }
  } else {
    term = kECmap;
    const int k = t - cmapBase;
    if (k < T.ncmap && t < end) {
      const int4 a = T.cmapA[k], b = T.cmapB[k];
      const Torsion t1 = torsion(pos, a.x, a.y, a.z, a.w, box);
      const Torsion t2 = torsion(pos, b.x, b.y, b.z, b.w, box);
      float d1, d2;
      e = cmap_energy(T, T.cmapMap[k], t1.phi, t2.phi, d1, d2);
      torsion_force(t1, d1, a.x, a.y, a.z, a.w, combined, n);
      torsion_force(t2, d2, b.x, b.y, b.z, b.w, combined, n);
    }
  }
  if (E) warp_add_energy(energy + term, e);
}

// frc_sum_linear_iterate + frc_sum_linear_forces: each atom's bonded slots are summed, then the
// nonbonded and (on PME steps) reciprocal forces are added.
template<bool Compact>
__global__ void sum_forces_kernel(ForceParts fp) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a < fp.n) sum_force<Compact>(fp, a);
}

}  // namespace

BondedForces::BondedForces(int natoms, const std::vector<Bond>& bonds, const std::vector<Angle>& angles,
                           const std::vector<Dihedral>& dihedrals, bool allowCompact)
    : n_(natoms), count_(natoms) {
  std::vector<int> cnt(natoms, 0);
  auto slot = [&](int a) { return cnt[a]++; };
  std::vector<int2> ba;
  std::vector<float2> bp;
  for (auto& b : bonds) {
    ba.push_back({b.i, b.j});
    slot(b.i); slot(b.j);
    bp.push_back({(float)b.k, (float)b.r0});
  }
  std::vector<int4> aa;
  std::vector<float2> ap;
  for (auto& a : angles) {
    aa.push_back({a.i, a.j, a.k, 0});
    slot(a.i); slot(a.j); slot(a.k);
    ap.push_back({(float)a.kt, (float)a.t0});
  }
  std::vector<int4> da;
  std::vector<float4> dp;
  // Combine Fourier components with identical atom quadruples: evaluate the geometry
  // and emit its four atomic force updates only once.
  std::map<std::array<int, 4>, std::vector<const Dihedral*>> groups;
  for (const auto& d : dihedrals)
    if (d.kp != 0.0) groups[{d.i, d.j, d.k, d.l}].push_back(&d);
  std::vector<int2> dr;
  for (const auto& kv : groups) {
    auto a = kv.first;
    da.push_back({a[0], a[1], a[2], a[3]});
    for (int i : a) slot(i);
    int first = (int)dp.size();
    for (auto pd : kv.second) {
      const auto& d = *pd;
      dp.push_back({(float)d.kp, (float)std::cos(d.phase), (float)d.n, (float)std::sin(d.phase)});
    }
    dr.push_back({first, (int)dp.size()});
  }
  int maxSlots = cnt.empty() ? 0 : *std::max_element(cnt.begin(), cnt.end());
  for (int& c : cnt) c = std::min(c, 1);  // forces are accumulated in a single entry per atom
  if (allowCompact && maxSlots > 0) {
    const auto first = std::find(cnt.begin(), cnt.end(), 1);
    const auto last = std::find(cnt.rbegin(), cnt.rend(), 1).base();
    const int count = int(last - first);
    if (count < natoms) {
      compact_ = true;
      first_ = int(first - cnt.begin());
      count_ = count;
    }
  }
  if (!compact_) slotCount_.upload(cnt);
  bondAtoms_.upload(ba); bondParams_.upload(bp);
  angleAtoms_.upload(aa); angleParams_.upload(ap);
  dihedAtoms_.upload(da); dihedParams_.upload(dp); dihedRanges_.upload(dr);
  combined_.resize((size_t)count_);
  log_printf("# Bonded: %zu bonds, %zu angles, %zu dihedral terms (up to %d per atom)\n", ba.size(), aa.size(),
              da.size(), maxSlots);
}

namespace {
// Periodic cubic spline through y (spacing h): first derivatives at the knots.
std::vector<double> periodic_spline_derivative(const std::vector<double>& y, double h) {
  const int n = (int)y.size();
  std::vector<std::vector<double>> A(n, std::vector<double>(n + 1, 0.0));
  for (int k = 0; k < n; ++k) {  // M[k-1] + 4 M[k] + M[k+1] = 6 (y[k+1] - 2 y[k] + y[k-1]) / h^2
    A[k][(k + n - 1) % n] += 1.0;
    A[k][k] += 4.0;
    A[k][(k + 1) % n] += 1.0;
    A[k][n] = 6.0 * (y[(k + 1) % n] - 2.0 * y[k] + y[(k + n - 1) % n]) / (h * h);
  }
  for (int c = 0; c < n; ++c) {  // Gaussian elimination (diagonally dominant)
    for (int r = c + 1; r < n; ++r) {
      const double f = A[r][c] / A[c][c];
      if (f == 0.0) continue;
      for (int k = c; k <= n; ++k) A[r][k] -= f * A[c][k];
    }
  }
  std::vector<double> M(n);
  for (int r = n - 1; r >= 0; --r) {
    double s = A[r][n];
    for (int k = r + 1; k < n; ++k) s -= A[r][k] * M[k];
    M[r] = s / A[r][r];
  }
  std::vector<double> d(n);
  for (int k = 0; k < n; ++k) d[k] = (y[(k + 1) % n] - y[k]) / h - h * (2.0 * M[k] + M[(k + 1) % n]) / 6.0;
  return d;
}

// Bicubic patch on the unit square from corner values f, f_t, f_u, f_tu (corners 00, 10, 11, 01): coefficients
// c[a][b] of t^a u^b, from the 16 interpolation conditions (matrix inverted once).
struct Bicubic {
  double inv[16][16];
  Bicubic() {
    double M[16][32] = {};
    const int corner[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    for (int q = 0; q < 4; ++q) {
      const double t = corner[q][0], u = corner[q][1];
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
          const int col = 4 * a + b;
          auto pw = [](double x, int p) { return p < 0 ? 0.0 : std::pow(x, p); };
          M[q][col] = pw(t, a) * pw(u, b);
          M[4 + q][col] = a * pw(t, a - 1) * pw(u, b);
          M[8 + q][col] = b * pw(t, a) * pw(u, b - 1);
          M[12 + q][col] = a * b * pw(t, a - 1) * pw(u, b - 1);
        }
    }
    for (int r = 0; r < 16; ++r) M[r][16 + r] = 1.0;
    for (int c = 0; c < 16; ++c) {
      int piv = c;
      for (int r = c + 1; r < 16; ++r)
        if (std::fabs(M[r][c]) > std::fabs(M[piv][c])) piv = r;
      for (int k = 0; k < 32; ++k) std::swap(M[c][k], M[piv][k]);
      const double d = M[c][c];
      for (int k = 0; k < 32; ++k) M[c][k] /= d;
      for (int r = 0; r < 16; ++r) {
        if (r == c || M[r][c] == 0.0) continue;
        const double f = M[r][c];
        for (int k = 0; k < 32; ++k) M[r][k] -= f * M[c][k];
      }
    }
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c) inv[r][c] = M[r][16 + c];
  }
};
}  // namespace

void BondedForces::set_charmm(const Topology& top) {
  std::vector<int2> ua;
  std::vector<float2> up;
  for (auto& b : top.ureyBradley) { ua.push_back({b.i, b.j}); up.push_back({(float)b.k, (float)b.r0}); }
  std::vector<int4> ia;
  std::vector<float2> ip;
  for (auto& m : top.impropers) { ia.push_back({m.i, m.j, m.k, m.l}); ip.push_back({(float)m.k0, (float)m.psi0}); }
  std::vector<int4> ca, cb;
  std::vector<int> cm;
  for (auto& c : top.cmaps) {
    ca.push_back({c.a[0], c.a[1], c.a[2], c.a[3]});
    cb.push_back({c.a[4], c.a[5], c.a[6], c.a[7]});
    cm.push_back(c.map);
  }
  static const Bicubic bc;
  std::vector<float> coef;
  std::vector<int> size, offset;
  for (const auto& g : top.cmapGrids) {
    const int n = g.n;
    const double h = 2.0 * M_PI / n;
    auto V = [&](int i, int j) { return g.v[((i % n + n) % n) * n + ((j % n + n) % n)]; };
    std::vector<double> dphi(n * n), dpsi(n * n), dboth(n * n);
    for (int j = 0; j < n; ++j) {  // along phi (first index)
      std::vector<double> y(n);
      for (int i = 0; i < n; ++i) y[i] = V(i, j);
      auto d = periodic_spline_derivative(y, h);
      for (int i = 0; i < n; ++i) dphi[i * n + j] = d[i];
    }
    for (int i = 0; i < n; ++i) {  // along psi
      std::vector<double> y(n);
      for (int j = 0; j < n; ++j) y[j] = V(i, j);
      auto d = periodic_spline_derivative(y, h);
      for (int j = 0; j < n; ++j) dpsi[i * n + j] = d[j];
    }
    for (int j = 0; j < n; ++j) {  // cross: d/dphi of dpsi
      std::vector<double> y(n);
      for (int i = 0; i < n; ++i) y[i] = dpsi[i * n + j];
      auto d = periodic_spline_derivative(y, h);
      for (int i = 0; i < n; ++i) dboth[i * n + j] = d[i];
    }
    offset.push_back((int)coef.size());
    size.push_back(n);
    auto at = [&](const std::vector<double>& a, int i, int j) { return a[((i % n + n) % n) * n + ((j % n + n) % n)]; };
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        const int ci[4] = {i, i + 1, i + 1, i}, cj[4] = {j, j, j + 1, j + 1};
        double rhs[16];
        for (int q = 0; q < 4; ++q) {
          rhs[q] = V(ci[q], cj[q]);
          rhs[4 + q] = h * at(dphi, ci[q], cj[q]);
          rhs[8 + q] = h * at(dpsi, ci[q], cj[q]);
          rhs[12 + q] = h * h * at(dboth, ci[q], cj[q]);
        }
        for (int r = 0; r < 16; ++r) {
          double s = 0;
          for (int c = 0; c < 16; ++c) s += bc.inv[r][c] * rhs[c];
          coef.push_back((float)s);
        }
      }
  }
  ubAtoms_.upload(ua.empty() ? std::vector<int2>{{0, 0}} : ua);
  ubPrm_.upload(up.empty() ? std::vector<float2>{{0, 0}} : up);
  impAtoms_.upload(ia.empty() ? std::vector<int4>{{0, 0, 0, 0}} : ia);
  impPrm_.upload(ip.empty() ? std::vector<float2>{{0, 0}} : ip);
  cmapA_.upload(ca.empty() ? std::vector<int4>{{0, 0, 0, 0}} : ca);
  cmapB_.upload(cb.empty() ? std::vector<int4>{{0, 0, 0, 0}} : cb);
  cmapMap_.upload(cm.empty() ? std::vector<int>{0} : cm);
  cmapCoef_.upload(coef.empty() ? std::vector<float>{0.f} : coef);
  cmapSize_.upload(size.empty() ? std::vector<int>{1} : size);
  cmapOffset_.upload(offset.empty() ? std::vector<int>{0} : offset);
  nub_ = (int)ua.size();
  nimp_ = (int)ia.size();
  ncmap_ = (int)ca.size();
  charmm_ = true;
}

void BondedForces::compute(const float4* pos, const Box& box, double* energy, bool withEnergy, cudaStream_t s) {
  int nb = (int)bondAtoms_.size(), na = (int)angleAtoms_.size(), nd = (int)dihedAtoms_.size();
  auto align = [](int x) { return (x + 31) / 32 * 32; };
  int angleBase = align(nb), dihedBase = angleBase + align(na), end = dihedBase + nd;
  CUDA_CHECK(cudaMemsetAsync(combined_.data(), 0, sizeof(float3) * count_, s));
  if (!end && !charmm_) return;
  Terms T{bondAtoms_.data(), bondParams_.data(), angleAtoms_.data(), angleParams_.data(),
          dihedAtoms_.data(), dihedParams_.data(), dihedRanges_.data(), nb, na, nd};
  float3* dst = fixed_.size() ? reinterpret_cast<float3*>(fixed_.data()) : combined_.data();
  const int nsigned = fixed_.size() ? -n_ : count_;
  if (end) {
    auto kernel = withEnergy ? bonded_kernel<true, true, true> : bonded_kernel<false, true, true>;
    if (compact_)
      kernel = withEnergy ? bonded_kernel<true, false, false> : bonded_kernel<false, false, false>;
    kernel<<<blocks_for(end, kThreads), kThreads, 0, s>>>(T, angleBase, dihedBase, pos, box, dst, nsigned, first_, energy);
  }

  if (charmm_) {
    const int impBase = align(nub_), cmapBase = impBase + align(nimp_), cend = cmapBase + ncmap_;
    if (cend) {
      CharmmTerms C{ubAtoms_.data(), ubPrm_.data(), nub_, impAtoms_.data(), impPrm_.data(), nimp_, cmapA_.data(),
                    cmapB_.data(), cmapMap_.data(), ncmap_, cmapCoef_.data(), cmapSize_.data(), cmapOffset_.data()};
      auto ck = withEnergy ? charmm_kernel<true> : charmm_kernel<false>;
      ck<<<blocks_for(cend, kThreads), kThreads, 0, s>>>(C, impBase, cmapBase, cend, pos, box, dst, nsigned, energy);
    }
  }
  if (fixed_.size())
    det_to_float_kernel<<<blocks_for(3 * n_, 256), 256, 0, s>>>(3 * n_, fixed_.data(), reinterpret_cast<float*>(combined_.data()));
  CUDA_CHECK_LAUNCH();
}

void BondedForces::set_deterministic(bool on) {
  if (on) { fixed_.resize(3 * (size_t)n_); fixed_.zero(); }
  else fixed_.resize(0);
}

void BondedForces::sum_forces(ForceParts parts, cudaStream_t s) {
  auto kernel = compact_ ? sum_forces_kernel<true> : sum_forces_kernel<false>;
  kernel<<<blocks_for(n_, 256), 256, 0, s>>>(parts);
  CUDA_CHECK_LAUNCH();
}

}  // namespace acemd
