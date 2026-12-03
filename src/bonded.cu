#include "bonded.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <limits>
#include <array>

#include "fixed_point.cuh"
#include "bonded_correction.cuh"

namespace acemd {
namespace {

constexpr int kThreads = 128;
constexpr int kOwnerTile = 64;
constexpr int kPositionOwnerTile = 32;
constexpr int kEdgeOwnerTile = 16;
constexpr int kGeometryCapacity = 128; // Local atoms, or edges with one direction bit each.

// Each term adds its forces to the atoms' bonded force with float atomics (one entry per atom).
// ACEMD wrote one slot per (term, atom) and summed the slots per atom; for protein atoms with up
// to ~70 slots that summation was a long serial chain of loads (measured: most of the Langevin
// kernel's time).
// n < 0: deterministic mode, `combined` is the 64-bit fixed-point buffer of -n atoms
__device__ __forceinline__ void put(float3* combined, int n, int, int atom, float3 F) {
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

template<int Tile, int Fix=0, bool Local=false>
struct BondSink {
  float3* dest;
  int n, base;
  int* coarse;
  int* fine;
  float fixLimit;

  static constexpr float scale = 4096.f;
  static constexpr float fineScale = 16777216.f;

  __device__ __forceinline__ void add(int slot, int atom, float3 f) const {
    if constexpr (Tile == 0) {
      put(dest, n, slot, atom, f);
    } else {
      const unsigned a = unsigned(Local ? atom : atom - base);
      if (a < Tile) {
        if constexpr (Fix) {
          if (fabsf(f.x) < fixLimit && fabsf(f.y) < fixLimit && fabsf(f.z) < fixLimit) {
            const int x=__float2int_rn(f.x*scale), y=__float2int_rn(f.y*scale), z=__float2int_rn(f.z*scale);
            atomicAdd(coarse+a,x); atomicAdd(coarse+Tile+a,y); atomicAdd(coarse+2*Tile+a,z);
            {
              // The residual uses the nearest coarse point; its scaled magnitude never
              // exceeds 2048, so even 4096 terms in a tile fit with ample headroom.
              atomicAdd(fine+a,__float2int_rn(fmaf(float(x),-1.f/scale,f.x)*fineScale));
              atomicAdd(fine+Tile+a,__float2int_rn(fmaf(float(y),-1.f/scale,f.y)*fineScale));
              atomicAdd(fine+2*Tile+a,__float2int_rn(fmaf(float(z),-1.f/scale,f.z)*fineScale));
            }
            return;
          }
        }
        // Keep large or nonfinite contributions on the floating-point path.
        float* p = reinterpret_cast<float*>(dest);
        atomicAdd(p + a, f.x);
        atomicAdd(p + Tile + a, f.y);
        atomicAdd(p + 2 * Tile + a, f.z);
      }
    }
  }

  __device__ __forceinline__ float3 image(float3 d, Box b) const {
    if constexpr (Tile != 0) b.tri = 0;
    return min_image(d, b);
  }
};

// Every entry is the wrapped displacement of its canonical atom pair, and
// the displacement's squared norm. rintf and round-to-nearest arithmetic
// preserve its negative for the reverse pair (up to signed zeros).
__device__ __forceinline__ float4 edge_value(const float4* cache, unsigned id) {
  float4 e=cache[id & (kGeometryCapacity - 1)];
  if (id & kGeometryCapacity) { e.x=-e.x; e.y=-e.y; e.z=-e.z; }
  return e;
}

template<bool Edge, class Sink>
__device__ __forceinline__ float4 eval_edge(const float4* pos, int i, int j, const Box& box,
                                           const Sink& sink, unsigned id) {
  if constexpr (Edge) return edge_value(pos,id);
  const float3 d=sink.image(sub(pos[i],pos[j]),box);
  return make_float4(d.x,d.y,d.z,dot(d,d));
}

template<bool Edge=false, int Tile, int Fix, bool Local>
__device__ __forceinline__ float bond_eval(int2 a, int2 sl, float2 p,
                                           const float4* __restrict__ pos, Box box, BondSink<Tile,Fix,Local> sink,
                                           unsigned edge=0) {
  float e;
  {
    const float4 geom = eval_edge<Edge>(pos,a.x,a.y,box,sink,edge);
    const float3 d = make_float3(geom.x,geom.y,geom.z);
    float r = sqrtf(geom.w);
    float dr = r - p.y;
    float3 F = scale(d, -2.0f * p.x * dr / r);
    sink.add(sl.x, a.x, F);
    sink.add(sl.y, a.y, scale(F, -1.0f));
    e = p.x * dr * dr;
  }
  return e;
}


template<int Tile, int Fix>
__device__ __forceinline__ float bond_term(int t, const int2* __restrict__ atoms, const int2* __restrict__ slots,
                                           const float2* __restrict__ prm, const float4* __restrict__ pos, Box box,
                                           BondSink<Tile,Fix> sink) {
  return bond_eval(atoms[t], slots[t], prm[t], pos, box, sink);
}
template<bool Edge=false, int Tile, int Fix, bool Local>
__device__ __forceinline__ float angle_eval(int4 a, int4 sl, float2 p,
                                           const float4* __restrict__ pos, Box box, BondSink<Tile,Fix,Local> sink,
                                           unsigned edge=0) {
  float e;
  {
    const float4 ij=eval_edge<Edge>(pos,a.x,a.y,box,sink,edge);
    const float4 kj=eval_edge<Edge>(pos,a.z,a.y,box,sink,edge>>8);
    const float3 rij=make_float3(ij.x,ij.y,ij.z), rkj=make_float3(kj.x,kj.y,kj.z);
    float inv_ij = rsqrtf(ij.w), inv_kj = rsqrtf(kj.w);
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
    sink.add(sl.x, a.x, Fi);
    sink.add(sl.z, a.z, Fk);
    sink.add(sl.y, a.y, make_float3(-Fi.x - Fk.x, -Fi.y - Fk.y, -Fi.z - Fk.z));
    e = p.x * dth * dth;
  }
  return e;
}


template<int Tile, int Fix>
__device__ __forceinline__ float angle_term(int t, const int4* __restrict__ atoms, const int4* __restrict__ slots,
                                            const float2* __restrict__ prm, const float4* __restrict__ pos, Box box,
                                            BondSink<Tile,Fix> sink) {
  return angle_eval(atoms[t], slots[t], prm[t], pos, box, sink);
}
template<bool Edge=false, int Tile, int Fix, bool Local>
__device__ __forceinline__ float dihedral_eval(int4 a, int4 sl, const float4* __restrict__ prm, int2 rg,
                                           const float4* __restrict__ pos, Box box, BondSink<Tile,Fix,Local> sink,
                                           unsigned edge=0) {
  float e;
  {
    const float4 ij=eval_edge<Edge>(pos,a.x,a.y,box,sink,edge);
    const float4 kj=eval_edge<Edge>(pos,a.z,a.y,box,sink,edge>>8);
    const float4 kl=eval_edge<Edge>(pos,a.z,a.w,box,sink,edge>>16);
    const float3 rij=make_float3(ij.x,ij.y,ij.z), rkj=make_float3(kj.x,kj.y,kj.z), rkl=make_float3(kl.x,kl.y,kl.z);
    float3 mm = cross(rij, rkj), nn = cross(rkj, rkl);
    float m2 = dot(mm, mm), n2 = dot(nn, nn), kj2 = kj.w;
    float nrkj = sqrtf(kj2);
    // Integer-period torsions can be evaluated directly on the unit circle, avoiding
    // atan2 followed by sin/cos. The host stores cos(phase), sin(phase) in y,w.
    const float invmn = rsqrtf(m2 * n2);
    const float cp = dot(mm, nn) * invmn;
    const float sp = nrkj * dot(rij, nn) * invmn;
    float dEdphi = 0.0f;
    e = 0.0f;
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
    sink.add(sl.x, a.x, fi);
    sink.add(sl.y, a.y, make_float3(sv.x - fi.x, sv.y - fi.y, sv.z - fi.z));
    sink.add(sl.z, a.z, make_float3(-fl.x - sv.x, -fl.y - sv.y, -fl.z - sv.z));
    sink.add(sl.w, a.w, fl);
  }
  return e;
}


template<int Tile, int Fix>
__device__ __forceinline__ float dihedral_term(int t, const int4* __restrict__ atoms,
                                               const int4* __restrict__ slots, const float4* __restrict__ prm,
                                               const int2* __restrict__ ranges, const float4* __restrict__ pos, Box box, BondSink<Tile,Fix> sink) {
  return dihedral_eval(atoms[t], slots[t], prm, ranges[t], pos, box, sink);
}
struct Terms {
  const int2* bondAtoms; const int2* bondSlots; const float2* bondPrm;
  const int4* angleAtoms; const int4* angleSlots; const float2* anglePrm;
  const int4* dihedAtoms; const int4* dihedSlots; const float4* dihedPrm; const int2* dihedRanges;
  int nb, na, nd;
};

// All bonded terms in one launch: threads [0,nb) bonds, [nb,nb+na) angles, then dihedrals.
// Warps are aligned to term types so each warp's energy goes to one accumulator.
template <bool E>
__global__ void bonded_kernel(Terms T, int angleBase, int dihedBase, int end, const float4* __restrict__ pos, Box box,
                              float3* combined, int n, double* energy) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  const BondSink<0> sink{combined, n, 0, nullptr, nullptr, 0.f};
  float e = 0.0f;
  int term = kEBond;
  if (t < angleBase) {
    if (t < T.nb) e = bond_term(t, T.bondAtoms, T.bondSlots, T.bondPrm, pos, box, sink);
  } else if (t < dihedBase) {
    term = kEAngle;
    int k = t - angleBase;
    if (k < T.na) e = angle_term(k, T.angleAtoms, T.angleSlots, T.anglePrm, pos, box, sink);
  } else {
    term = kEDihedral;
    int k = t - dihedBase;
    if (k < T.nd) e = dihedral_term(k, T.dihedAtoms, T.dihedSlots, T.dihedPrm, T.dihedRanges, pos, box, sink);
  }
  (void)end;
  if (E) warp_add_energy(energy + term, e);
}

// Each tile owns a disjoint set of destination atoms. A term is listed once
// in each tile touched by one of its atoms; only that tile's forces are emitted.
// Padding keeps every warp on one force law, including the heavier torsions.
template<int Tile, bool Fix, int Cache=0>
__global__ void bonded_tiles_kernel(Terms T, const int4* __restrict__ tiles, const int* __restrict__ list,
                                    const float4* __restrict__ pos, Box box, float3* combined, int n,
                                    BccCorrectionsView corr, float fixLimit,
                                    const int2* __restrict__ localTerms, const int2* __restrict__ localRange,
                                    const int* __restrict__ localAtoms,
                                    const int4* __restrict__ edgeTerms, const int2* __restrict__ edges) {
  __shared__ float4 ps[Cache ? kGeometryCapacity : 1];
  __shared__ float f[3 * Tile];
  __shared__ int q[Fix ? 3 * Tile : 1];
  __shared__ int z[Fix ? 3 * Tile : 1];
  const int4 meta = tiles[blockIdx.x];  // base atom, cumulative angle/dihedral/end indices
  const int start = blockIdx.x ? tiles[blockIdx.x - 1].w : 0;
  const int t = threadIdx.x;
  const int a = meta.x + t;
  if (t < Tile) {
    f[t] = f[Tile + t] = f[2 * Tile + t] = 0.f;
    if constexpr (Fix) q[t] = q[Tile+t] = q[2*Tile+t] = 0;
    if constexpr (Fix) z[t] = z[Tile+t] = z[2*Tile+t] = 0;
  }
  if constexpr (Cache) {
    const auto r = localRange[blockIdx.x];
    for (int i=t; i<r.y; i+=blockDim.x) {
      if constexpr (Cache==1) {
        const int ia=localAtoms[r.x+i];
        if (ia>=0) ps[i]=pos[ia];
      } else {
        Box ob=box; ob.tri=0;
        const int2 ab=edges[r.x+i];
        const float3 d=min_image(sub(pos[ab.x],pos[ab.y]),ob);
        ps[i]=make_float4(d.x,d.y,d.z,dot(d,d));
      }
    }
  }
  __syncthreads();
  const BondSink<Tile,Fix,(Cache!=0)> sink{reinterpret_cast<float3*>(f), n, meta.x,
                              Fix ? q : nullptr, Fix ? z : nullptr, fixLimit};
  for (int k = start + t; k < meta.w; k += blockDim.x) {
    if constexpr (Cache) {
      int term; unsigned ids, ed=0;
      if constexpr (Cache==1) {
        const int2 rec=localTerms[k];
        term=rec.x; ids=unsigned(rec.y);
      } else {
        const int4 rec=edgeTerms[k];
        term=rec.x; ids=unsigned(rec.y); ed=unsigned(rec.z);
      }
      if (term<0) continue;
      const int4 a=make_int4(ids&255,(ids>>8)&255,(ids>>16)&255,ids>>24);
      if (k<meta.y) bond_eval<Cache==2>(make_int2(a.x,a.y),int2{},T.bondPrm[term],ps,box,sink,ed);
      else if (k<meta.z) angle_eval<Cache==2>(a,int4{},T.anglePrm[term],ps,box,sink,ed);
      else dihedral_eval<Cache==2>(a,int4{},T.dihedPrm,T.dihedRanges[term],ps,box,sink,ed);
    } else {
      const int term = list[k];
      if (term < 0) continue;
      if (k < meta.y) bond_term(term, T.bondAtoms, T.bondSlots, T.bondPrm, pos, box, sink);
      else if (k < meta.z) angle_term(term, T.angleAtoms, T.angleSlots, T.anglePrm, pos, box, sink);
      else dihedral_term(term, T.dihedAtoms, T.dihedSlots, T.dihedPrm, T.dihedRanges, pos, box, sink);
    }
  }
  __syncthreads();
  if (t < Tile && a < n) {
    auto component = [&](int k) {
      float v=f[k];
      if constexpr (Fix) v += z[k] * (1.f/BondSink<Tile,Fix>::fineScale);
      if constexpr (Fix) v += q[k] * (1.f/BondSink<Tile,Fix>::scale);
      return v;
    };
    float3 fs = make_float3(component(t),component(Tile+t),component(2*Tile+t));
    if (corr.start[a] != corr.end[a]) {
      box.tri = 0;
      const float3 fc = accumulate_bcc(corr, a, box, pos);
      fs.x += fc.x; fs.y += fc.y; fs.z += fc.z;
    }
    soa_store(combined, n, a, fs);
  }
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
  put(combined, n, 0, i, fi);
  put(combined, n, 0, j, make_float3(sv.x - fi.x, sv.y - fi.y, sv.z - fi.z));
  put(combined, n, 0, k, make_float3(-fl.x - sv.x, -fl.y - sv.y, -fl.z - sv.z));
  put(combined, n, 0, l, fl);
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
      put(combined, n, 0, a.x, F);
      put(combined, n, 0, a.y, scale(F, -1.0f));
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
__global__ void sum_forces_kernel(ForceParts fp) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a < fp.n) sum_force(fp, a);
}

}  // namespace

BondedForces::BondedForces(int natoms, const std::vector<Bond>& bonds, const std::vector<Angle>& angles,
                           const std::vector<Dihedral>& dihedrals)
    : n_(natoms) {
  std::vector<int> cnt(natoms, 0);
  auto slot = [&](int a) { return cnt[a]++; };
  std::vector<int2> ba, bs;
  std::vector<float2> bp;
  for (auto& b : bonds) {
    ba.push_back({b.i, b.j});
    bs.push_back({slot(b.i), slot(b.j)});
    bp.push_back({(float)b.k, (float)b.r0});
  }
  std::vector<int4> aa, as;
  std::vector<float2> ap;
  for (auto& a : angles) {
    aa.push_back({a.i, a.j, a.k, 0});
    int si = slot(a.i), sj = slot(a.j), sk = slot(a.k);
    as.push_back({si, sj, sk, 0});
    ap.push_back({(float)a.kt, (float)a.t0});
  }
  std::vector<int4> da, ds;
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
    ds.push_back({slot(a[0]), slot(a[1]), slot(a[2]), slot(a[3])});
    int first = (int)dp.size();
    for (auto pd : kv.second) {
      const auto& d = *pd;
      dp.push_back({(float)d.kp, (float)std::cos(d.phase), (float)d.n, (float)std::sin(d.phase)});
    }
    dr.push_back({first, (int)dp.size()});
  }
  int maxSlots = cnt.empty() ? 0 : *std::max_element(cnt.begin(), cnt.end());
  maxFanIn_=maxSlots;
  for (int& c : cnt) c = std::min(c, 1);  // forces are accumulated in a single entry per atom
  bondAtoms_.upload(ba); bondSlots_.upload(bs); bondParams_.upload(bp);
  angleAtoms_.upload(aa); angleSlots_.upload(as); angleParams_.upload(ap);
  dihedAtoms_.upload(da); dihedSlots_.upload(ds); dihedParams_.upload(dp); dihedRanges_.upload(dr);
  slotCount_.upload(cnt);
  combined_.resize((size_t)natoms);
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

void BondedForces::prepare_tiles(const int* activeDevice, int nActive) {
  const char* option = std::getenv("ACEMD_BONDED_OWNER");
  const int mode = option ? std::atoi(option) : 2;
  if (mode < 0 || mode > 2) fail("ACEMD_BONDED_OWNER must be 0..2");
  if (!mode || !nActive) return;
  int dev, sms, major, minor;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  // Ada is the tested architecture. The native shared integer path is used
  // only with a bounded fan-in. Otherwise keep the ordinary floating-point sum.
  if (major != 8 || minor != 9) return;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  std::vector<int> active(nActive);
  CUDA_CHECK(cudaMemcpy(active.data(), activeDevice, sizeof(int)*active.size(), cudaMemcpyDeviceToHost));
  std::vector<int2> bonds;
  std::vector<int4> angles, dihedrals;
  bondAtoms_.download(bonds); angleAtoms_.download(angles); dihedAtoms_.download(dihedrals);
  const size_t nTerms = bonds.size() + angles.size() + dihedrals.size();
  // Device list bounds and the loop induction variable are signed ints.
  const size_t indexLimit = size_t(std::numeric_limits<int>::max()) - kThreads;
  if (nTerms > indexLimit || size_t(n_) > indexLimit) return;
  float fixLimit = 0.f;
  if (mode == 2 && maxFanIn_ > 0 && maxFanIn_ <= 4096) {
    constexpr float scale = BondSink<kOwnerTile, true>::scale;
    // Strict bound on each accepted |F|*scale, even when converting the
    // integer threshold to float rounds upward. Rounding to nearest integer
    // gives sum of magnitudes <= 2^28 for any addition order. Each residual
    // integer has magnitude <= 2048; its sum is bounded by 4096*2048.
    const int cap = (1<<28) / maxFanIn_;
    fixLimit = std::nextafter(float(cap), 0.f) / scale;
  }

  // Prefer the existing plan. If bonded incidence is too sparse for a wave
  // of two-warp owners, halve the number of destinations per CTA. A one-warp
  // owner keeps the original four warps of term evaluation. A half-warp
  // owner has less work per block and uses two evaluation warps instead.
  // Only try the narrower plans with bounded fixed-point fan-in: they use
  // geometry caches to amortize the increasing inter-tile duplication.
  auto prepare = [&](int width, int cache) {
    const int nTiles = (n_ + width - 1) / width;
    if (nTiles < sms) return false;
    std::vector<std::array<std::vector<int>, 3>> lists(nTiles);
    std::vector<char> corrTile(nTiles);
    for (int atom : active) corrTile[atom / width] = 1;
    size_t work = 0;
    auto record = [&](int kind, int term, std::initializer_list<int> atoms) {
      std::array<int, 4> covered{};
      int count = 0;
      for (int i : atoms) {
        const int tile = i / width;
        if (std::find(covered.begin(), covered.begin()+count, tile) == covered.begin()+count) {
          lists[tile][kind].push_back(term);
          covered[count++] = tile;
          ++work;
        }
      }
    };
    for (int i=0; i<(int)bonds.size(); ++i) record(0, i, {bonds[i].x,bonds[i].y});
    for (int i=0; i<(int)angles.size(); ++i) record(1, i, {angles[i].x,angles[i].y,angles[i].z});
    for (int i=0; i<(int)dihedrals.size(); ++i) record(2, i, {dihedrals[i].x,dihedrals[i].y,dihedrals[i].z,dihedrals[i].w});
    if (work > 2 * nTerms) return false;
    int populated = 0;
    for (int t=0; t<nTiles; ++t)
      if (corrTile[t] || !lists[t][0].empty() || !lists[t][1].empty() || !lists[t][2].empty()) ++populated;
    if (populated < sms) return false;

    std::vector<int4> tiles, eTerms;
    std::vector<int> list, pAtoms;
    std::vector<int2> pTerms, ranges, ePairs;
    size_t padded = 0, maxWork = 0;
    for (int t=0; t<nTiles; ++t) {
      const auto& bin=lists[t];
      const size_t w=bin[0].size() + bin[1].size() + bin[2].size();
      if (!w && !corrTile[t]) continue;
      maxWork = std::max(maxWork, w);
      int bounds[3];
      // IDs [0,width) always designate owner atoms. Halo IDs never receive
      // a force, including in the edge-cache variant where they aren't read.
      const int base = t * width;
      std::vector<int> local(cache ? width : 0, -1);
      std::map<int,int> halo;
      auto local_id = [&](int atom) {
        const int r = atom - base;
        if (unsigned(r) < unsigned(width)) { local[r] = atom; return unsigned(r); }
        const auto [it,inserted] = halo.insert({atom,int(local.size())});
        if (inserted) local.push_back(atom);
        return unsigned(it->second);
      };
      std::map<std::pair<int,int>,int> edgeMap;
      std::vector<int2> tileEdges;
      auto edge_id = [&](int i, int j) {
        const auto [it,inserted] = edgeMap.insert({std::minmax(i,j),int(tileEdges.size())});
        if (inserted) tileEdges.push_back(make_int2(it->first.first,it->first.second));
        return unsigned(it->second) | (i > j ? kGeometryCapacity : 0u);
      };
      for (int k=0; k<3; ++k) {
        const size_t next = padded + (bin[k].size() + 31) / 32 * 32;
        if (next > indexLimit) return false;
        if (!cache) {
          list.insert(list.end(), bin[k].begin(), bin[k].end());
          list.resize(next, -1);
        } else {
          for (int j : bin[k]) {
            const int4 a = k==0 ? make_int4(bonds[j].x,bonds[j].y,0,0) : (k==1 ? angles[j] : dihedrals[j]);
            const unsigned v0 = local_id(a.x), v1 = local_id(a.y);
            const unsigned v2 = k==0 ? 0u : local_id(a.z);
            const unsigned v3 = k!=2 ? 0u : local_id(a.w);
            if (local.size() > kGeometryCapacity) return false;
            const int ids = int(v0 | (v1<<8) | (v2<<16) | (v3<<24));
            if (cache==1) pTerms.push_back(make_int2(j,ids));
            else {
              const unsigned e0 = edge_id(a.x,a.y);
              const unsigned e1 = k==0 ? 0u : edge_id(a.z,a.y);
              const unsigned e2 = k!=2 ? 0u : edge_id(a.z,a.w);
              if (tileEdges.size() > kGeometryCapacity) return false;
              eTerms.push_back(make_int4(j,ids,int(e0 | (e1<<8) | (e2<<16)),0));
            }
          }
          if (cache==1) pTerms.resize(next, make_int2(-1,0));
          else eTerms.resize(next, make_int4(-1,0,0,0));
        }
        bounds[k] = int(padded = next);
      }
      if (cache==1) {
        if (pAtoms.size() + local.size() > indexLimit) return false;
        ranges.push_back(make_int2(int(pAtoms.size()),int(local.size())));
        pAtoms.insert(pAtoms.end(),local.begin(),local.end());
      } else if (cache==2) {
        if (ePairs.size() + tileEdges.size() > indexLimit) return false;
        ranges.push_back(make_int2(int(ePairs.size()),int(tileEdges.size())));
        ePairs.insert(ePairs.end(),tileEdges.begin(),tileEdges.end());
      }
      tiles.push_back(make_int4(base,bounds[0],bounds[1],bounds[2]));
    }

    // Commit only complete plans: overflow or insufficient cache capacity
    // leaves the original non-owner force path available.
    std::vector<int> counts;
    slotCount_.download(counts);
    for (int atom : active) counts[atom] = 1;
    fusedSlotCount_.upload(counts);
    tileTerms_.upload(list);
    tilePosRange_.upload(ranges);
    tileLocalTerms_.upload(pTerms); tilePosAtoms_.upload(pAtoms);
    tileEdgeTerms_.upload(eTerms); tileEdges_.upload(ePairs);
    tiles_.upload(tiles);
    ownerWidth_ = width;
    fixLimit_ = fixLimit;
    combined_.zero();
    log_printf("# Bonded owner tiles: %zu CTAs for %d SMs, %zu/%zu listed terms, max %zu per tile, fixed %d, width %d, cache %d\n",
               tiles.size(), sms, work, nTerms, maxWork, fixLimit_ > 0.f, width, cache);
    return true;
  };
  if (prepare(kOwnerTile,0)) return;
  if (fixLimit && !prepare(kPositionOwnerTile,1)) prepare(kEdgeOwnerTile,2);
}

void BondedForces::compute(const float4* pos, const Box& box, double* energy, bool withEnergy, cudaStream_t s,
                           const BccCorrectionsView& corr) {
  int nb = (int)bondAtoms_.size(), na = (int)angleAtoms_.size(), nd = (int)dihedAtoms_.size();
  auto align = [](int x) { return (x + 31) / 32 * 32; };
  int angleBase = align(nb), dihedBase = angleBase + align(na), end = dihedBase + nd;
  Terms T{bondAtoms_.data(), bondSlots_.data(), bondParams_.data(), angleAtoms_.data(), angleSlots_.data(),
          angleParams_.data(), dihedAtoms_.data(), dihedSlots_.data(), dihedParams_.data(), dihedRanges_.data(), nb, na, nd};
  if (!withEnergy && corr.start) {
    const auto kernel = ownerWidth_==kPositionOwnerTile ? bonded_tiles_kernel<kPositionOwnerTile,true,1> :
                        ownerWidth_==kEdgeOwnerTile ? bonded_tiles_kernel<kEdgeOwnerTile,true,2> :
                        fixLimit_ > 0.f ? bonded_tiles_kernel<kOwnerTile,true> : bonded_tiles_kernel<kOwnerTile,false>;
    const int threads = ownerWidth_==kEdgeOwnerTile ? kThreads / 2 : kThreads;
    kernel<<<int(tiles_.size()), threads, 0, s>>>(T, tiles_.data(), tileTerms_.data(), pos, box, combined_.data(), n_,
      corr, fixLimit_, tileLocalTerms_.data(), tilePosRange_.data(), tilePosAtoms_.data(), tileEdgeTerms_.data(), tileEdges_.data());
    CUDA_CHECK_LAUNCH();
    return;
  }
  CUDA_CHECK(cudaMemsetAsync(combined_.data(), 0, sizeof(float3) * n_, s));
  if (!end && !charmm_) return;
  auto k = withEnergy ? bonded_kernel<true> : bonded_kernel<false>;
  float3* dst = fixed_.size() ? reinterpret_cast<float3*>(fixed_.data()) : combined_.data();
  const int nsigned = fixed_.size() ? -n_ : n_;
  if (end) k<<<blocks_for(end, kThreads), kThreads, 0, s>>>(T, angleBase, dihedBase, end, pos, box, dst, nsigned, energy);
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
  sum_forces_kernel<<<blocks_for(n_, 256), 256, 0, s>>>(parts);
  CUDA_CHECK_LAUNCH();
}

}  // namespace acemd
