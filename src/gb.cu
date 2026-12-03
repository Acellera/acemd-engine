// Generalized Born implicit solvent: see gb.hpp. Three symmetric all-pairs passes compute the Born
// integrals, direct interactions, and chain forces. The per-atom double kernels preserve deterministic forces.
#include "gb.hpp"

#include <climits>
#include <cmath>

#include "log.hpp"

namespace acemd {
namespace {

constexpr int kThreads = 128;
constexpr double kKjToKcal = 1.0 / 4.184;
constexpr double kForceNmToA = kKjToKcal * 0.1;  // kJ/mol/nm -> kcal/mol/A

struct GbDev {
  int n, model;
  double alpha, beta, gamma, k, sa, probe, offset, rc2, invRc;
};

// Born integral term of atom i from atom j (OpenMM's I: or1 = or_i, sr2 = sr_j) and its r derivative
__device__ __forceinline__ double born_term(double r, double ori, double srj, double* dIdr) {
  if (r + srj < ori) { *dIdr = 0.0; return 0.0; }
  const double U = r + srj, D = fabs(r - srj);
  const bool lFromD = D > ori;
  const double L = lFromD ? D : ori, dL = lFromD ? (r > srj ? 1.0 : -1.0) : 0.0;
  const double iL = 1.0 / L, iU = 1.0 / U, lnLU = log(L / U), s2r = srj * srj / r;
  const double t = iU * iU - iL * iL;
  const double I = 0.5 * (iL - iU + 0.25 * (r - s2r) * t + 0.5 * lnLU / r);
  const double da = -dL * iL * iL + iU * iU;
  const double db = 0.25 * (1.0 + s2r / r) * t + 0.25 * (r - s2r) * (-2.0 * iU * iU * iU + 2.0 * dL * iL * iL * iL);
  const double dc = 0.5 * ((dL * iL - iU) / r - lnLU / (r * r));
  *dIdr = 0.5 * (da + db + dc);
  return I;
}

__device__ __forceinline__ double3 nm_pos(float4 p) { return make_double3(0.1 * p.x, 0.1 * p.y, 0.1 * p.z); }

__global__ void born_kernel(GbDev g, const float4* __restrict__ pos, const double* __restrict__ orad,
                            const double* __restrict__ srad, double* B, double* dBdI) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.n) return;
  const double3 xi = nm_pos(pos[i]);
  const double ori = orad[i];
  double I = 0.0;
  for (int j = 0; j < g.n; ++j) {
    if (j == i) continue;
    const double3 xj = nm_pos(pos[j]);
    const double dx = xj.x - xi.x, dy = xj.y - xi.y, dz = xj.z - xi.z, r2 = dx * dx + dy * dy + dz * dz;
    if (g.rc2 > 0 && r2 >= g.rc2) continue;
    double d;
    I += born_term(sqrt(r2), ori, srad[j], &d);
  }
  if (g.model == 1) {  // HCT
    const double b = 1.0 / (1.0 / ori - I);
    B[i] = b;
    dBdI[i] = b * b;
  } else {  // OBC
    const double R = ori + g.offset, psi = I * ori;
    const double th = tanh(g.alpha * psi - g.beta * psi * psi + g.gamma * psi * psi * psi);
    const double b = 1.0 / (1.0 / ori - th / R);
    B[i] = b;
    dBdI[i] = b * b * (1.0 - th * th) * (g.alpha - 2.0 * g.beta * psi + 3.0 * g.gamma * psi * psi) * ori / R;
  }
}

__global__ void gb_energy_kernel(GbDev g, const float4* __restrict__ pos, const double* __restrict__ q,
                                 const double* __restrict__ orad, const double* __restrict__ B, double* dEdB,
                                 float* force, double* energy, bool withEnergy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.n) return;
  const double3 xi = nm_pos(pos[i]);
  const double qi = q[i], Bi = B[i];
  double e = 0.0, dedb = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
  // self (polarization) and surface terms
  e += -0.5 * g.k * qi * qi / Bi;
  dedb += 0.5 * g.k * qi * qi / (Bi * Bi);
  if (g.sa > 0) {
    const double R = orad[i] + g.offset, rb = R / Bi, rb3 = rb * rb * rb;
    const double esa = g.sa * (R + g.probe) * (R + g.probe) * rb3 * rb3;
    e += esa;
    dedb += -6.0 * esa / Bi;
  }
  for (int j = 0; j < g.n; ++j) {
    if (j == i) continue;
    const double3 xj = nm_pos(pos[j]);
    const double dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z, r2 = dx * dx + dy * dy + dz * dz;
    if (g.rc2 > 0 && r2 >= g.rc2) continue;
    const double Bj = B[j], BB = Bi * Bj, ex = exp(-r2 / (4.0 * BB));
    const double f2 = r2 + BB * ex, f = sqrt(f2);
    const double kqq = g.k * qi * q[j];
    e += 0.5 * (-kqq * (1.0 / f - g.invRc));  // each pair is visited from both atoms
    const double dEdf = kqq / f2;
    const double dfdr_over_r = (1.0 - 0.25 * ex) / f;  // (df/dr)/r
    const double dfdBi = Bj * ex * (1.0 + r2 / (4.0 * BB)) / (2.0 * f);
    dedb += dEdf * dfdBi;
    const double w = -dEdf * dfdr_over_r;  // F_i = -dE/dr r_hat
    fx += w * dx; fy += w * dy; fz += w * dz;
  }
  dEdB[i] = dedb;
  force[i] += (float)(fx * kForceNmToA);
  force[g.n + i] += (float)(fy * kForceNmToA);
  force[2 * g.n + i] += (float)(fz * kForceNmToA);
  if (withEnergy) atomicAdd(energy, e * kKjToKcal);
}

__global__ void gb_chain_kernel(GbDev g, const float4* __restrict__ pos, const double* __restrict__ orad,
                                const double* __restrict__ srad, const double* __restrict__ dEdB,
                                const double* __restrict__ dBdI, float* force) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.n) return;
  const double3 xi = nm_pos(pos[i]);
  const double ori = orad[i], sri = srad[i], dEdIi = dEdB[i] * dBdI[i];
  double fx = 0.0, fy = 0.0, fz = 0.0;
  for (int j = 0; j < g.n; ++j) {
    if (j == i) continue;
    const double3 xj = nm_pos(pos[j]);
    const double dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z, r2 = dx * dx + dy * dy + dz * dz;
    if (g.rc2 > 0 && r2 >= g.rc2) continue;
    const double r = sqrt(r2);
    double di, dj;
    born_term(r, ori, srad[j], &di);   // I_i depends on r_ij
    born_term(r, orad[j], sri, &dj);   // I_j depends on r_ij
    const double dEdr = dEdIi * di + dEdB[j] * dBdI[j] * dj;
    const double w = -dEdr / r;
    fx += w * dx; fy += w * dy; fz += w * dz;
  }
  force[i] += (float)(fx * kForceNmToA);
  force[g.n + i] += (float)(fy * kForceNmToA);
  force[2 * g.n + i] += (float)(fz * kForceNmToA);
}

constexpr int kTile = 32;
constexpr unsigned kWarpMask = 0xffffffffu;

// Keep the integral and radius derivative reductions in double. The pair math is float.
using GbAccum = double;

struct Tile {
  int i, j, jBase, lane;
};

__device__ __forceinline__ long long triangle(int row) { return (long long)row * (row + 1) / 2; }

__device__ __forceinline__ Tile warp_tile(long long count) {
  const int lane = threadIdx.x & (kTile - 1);
  const long long warp = (long long)blockIdx.x * (blockDim.x / kTile) + threadIdx.x / kTile;
  if (warp >= count) return {-1, -1, 0, lane};
  int row = (int)(sqrtf(2.f * (float)warp + 0.25f) - 0.5f);
  // Correct floating point rounding at triangular boundaries.
  while (triangle(row) > warp) --row;
  while (triangle(row + 1) <= warp) ++row;
  return {(int)(warp - triangle(row)) * kTile + lane, row * kTile + lane, row * kTile, lane};
}

__device__ __forceinline__ float2 rotate(float2 a, int src) {
  return make_float2(__shfl_sync(kWarpMask, a.x, src), __shfl_sync(kWarpMask, a.y, src));
}

__device__ __forceinline__ float3 rotate(float3 a, int src) {
  return make_float3(__shfl_sync(kWarpMask, a.x, src), __shfl_sync(kWarpMask, a.y, src),
                     __shfl_sync(kWarpMask, a.z, src));
}

__device__ __forceinline__ float4 rotate(float4 a, int src) {
  return make_float4(__shfl_sync(kWarpMask, a.x, src), __shfl_sync(kWarpMask, a.y, src),
                     __shfl_sync(kWarpMask, a.z, src), __shfl_sync(kWarpMask, a.w, src));
}

__device__ __forceinline__ float3 separation_nm(float4 a, float4 b) {
  return make_float3(0.1f * (a.x - b.x), 0.1f * (a.y - b.y), 0.1f * (a.z - b.z));
}

template <bool HasCutoff>
__device__ __forceinline__ bool in_gb_range(float r2, float4 a, float4 b, double cutoff2) {
  if constexpr (!HasCutoff) return true;
  const float c2 = (float)cutoff2;
  if (fabsf(r2 - c2) > 8.f * 0x1p-23f * c2) return r2 < c2;
  // Use the original double comparison if rounding can change membership at the cutoff.
  const double3 x = nm_pos(a), y = nm_pos(b);
  const double dx = x.x - y.x, dy = x.y - y.y, dz = x.z - y.z;
  return dx * dx + dy * dy + dz * dz < cutoff2;
}

// For disjoint spheres, use I = [x/(1-x^2) - atanh(x)]/(2r), x = sr/r.
// This factors the cancellation in the original differences of inverse powers.
template <bool Derivative>
__device__ __forceinline__ float born_pair(float r, float ir, float ori, float sr) {
  if (r > sr + ori) {
    const float x = sr * ir;
    const float t = x / ((r - sr) * ir * (1.f + x));
    const float y = t + 0.5f * log1pf(-2.f * x / (1.f + x));
    if constexpr (Derivative) return -0.5f * ir * ir * (y + 2.f * x * t * t);
    return 0.5f * ir * y;
  }
  if (r + sr < ori) return 0.f;
  const float U = r + sr, D = fabsf(r - sr);
  const bool fromD = D > ori;
  const float L = fromD ? D : ori;
  const float iL = 1.f / L, iU = 1.f / U;
  const float delta = fromD ? 2.f * fminf(r, sr) : U - ori;
  const float diff = delta * iU * iL;
  const float lnLU = delta < 0.5f * U ? log1pf(-delta * iU) : logf(L * iU);
  const float s2r = sr * sr * ir, t = -diff * (iU + iL);
  if constexpr (!Derivative) return 0.5f * (diff + 0.25f * (r - s2r) * t + 0.5f * lnLU * ir);
  const float dL = fromD ? (r > sr ? 1.f : -1.f) : 0.f;
  const float da = iU * iU - dL * iL * iL;
  const float db = 0.25f * (1.f + s2r * ir) * t + 0.5f * (r - s2r) * (dL * iL * iL * iL - iU * iU * iU);
  const float dc = 0.5f * ir * (dL * iL - iU - lnLU * ir);
  return 0.5f * (da + db + dc);
}

__global__ void gb_prepare_kernel(int n, const float4* __restrict__ pos, const float* __restrict__ charge,
                                  float4* __restrict__ posQ, GbAccum* integral) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 p = pos[i];
  posQ[i] = make_float4(p.x, p.y, p.z, charge[i]);
  integral[i] = 0;
}

template <bool HasCutoff>
__global__ void born_tile_kernel(GbDev g, long long tiles, const float4* __restrict__ posQ,
                                 const float2* __restrict__ radii, GbAccum* integral) {
  const Tile tile = warp_tile(tiles);
  const int i = tile.i;
  if (i < 0) return;
  const float4 pi = i < g.n ? posQ[i] : float4{};
  const float2 ai = i < g.n ? radii[i] : float2{};
  float4 pj = tile.j < g.n ? posQ[tile.j] : float4{};
  float2 aj = tile.j < g.n ? radii[tile.j] : float2{};
  float ii = 0.f, ij = 0.f;
  const int src = (tile.lane + 1) & (kTile - 1);
  for (int step = 0; step < kTile; ++step) {
    const int j = tile.jBase + ((tile.lane + step) & (kTile - 1));
    if (i < g.n && j < g.n && i < j) {
      const float3 d = separation_nm(pi, pj);
      const float r2 = dot(d, d);
      // Coincident centers have a zero limiting Born integral.
      if (r2 > 0.f && in_gb_range<HasCutoff>(r2, pi, pj, g.rc2)) {
        const float ir = rsqrtf(r2), r = r2 * ir;
        ii += born_pair<false>(r, ir, ai.x, aj.y);
        ij += born_pair<false>(r, ir, aj.x, ai.y);
      }
    }
    pj = rotate(pj, src);
    aj = rotate(aj, src);
    ij = __shfl_sync(kWarpMask, ij, src);
  }
  if (i < g.n) atomicAdd(integral + i, (GbAccum)ii);
  if (tile.j < g.n) atomicAdd(integral + tile.j, (GbAccum)ij);
}

template <bool WithEnergy>
__global__ void born_finalize_kernel(GbDev g, const float4* __restrict__ posQ, const float2* __restrict__ radii,
                                     float* B, float* dBdI, GbAccum* dEdB, double* energy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.n) return;
  const double ori = radii[i].x, R = ori + g.offset;
  const double I = dEdB[i], qi = posQ[i].w;
  double b, dbdi;
  if (g.model == 1) {
    b = 1.0 / (1.0 / ori - I);
    dbdi = b * b;
  } else {
    const double psi = I * ori;
    const double th = tanh(g.alpha * psi - g.beta * psi * psi + g.gamma * psi * psi * psi);
    b = 1.0 / (1.0 / ori - th / R);
    dbdi = b * b * (1.0 - th * th) * (g.alpha - 2.0 * g.beta * psi + 3.0 * g.gamma * psi * psi) * ori / R;
  }
  B[i] = (float)b;
  dBdI[i] = (float)dbdi;
  const double self = -0.5 * g.k * qi * qi / b;
  double dedb = -self / b, e = self;
  if (g.sa > 0) {
    const double rb = R / b, rb3 = rb * rb * rb;
    const double esa = g.sa * (R + g.probe) * (R + g.probe) * rb3 * rb3;
    e += esa;
    dedb -= 6.0 * esa / b;
  }
  dEdB[i] = (GbAccum)dedb;
  if constexpr (WithEnergy) atomicAdd(energy, e * kKjToKcal);
}

__device__ __forceinline__ void add_gb_force(float* force, int i, int n, float3 f) {
  atomicAdd(force + i, (float)kForceNmToA * f.x);
  atomicAdd(force + n + i, (float)kForceNmToA * f.y);
  atomicAdd(force + 2 * n + i, (float)kForceNmToA * f.z);
}

template <bool HasCutoff, bool WithEnergy>
__global__ void gb_energy_tile_kernel(GbDev g, long long tiles, const float4* __restrict__ posQ,
                                      const float* __restrict__ B, GbAccum* dEdB, float* force, double* energy) {
  const Tile tile = warp_tile(tiles);
  const int i = tile.i;
  if (i < 0) return;
  const float4 pi = i < g.n ? posQ[i] : float4{};
  const float Bi = i < g.n ? B[i] : 0.f;
  float4 pj = tile.j < g.n ? posQ[tile.j] : float4{};
  float Bj = tile.j < g.n ? B[tile.j] : 0.f;
  float3 fi{}, fj{};
  float di = 0.f, dj = 0.f;
  double e = 0.0;
  const int src = (tile.lane + 1) & (kTile - 1);
  for (int step = 0; step < kTile; ++step) {
    const int j = tile.jBase + ((tile.lane + step) & (kTile - 1));
    if (i < g.n && j < g.n && i < j) {
      const float3 d = separation_nm(pi, pj);
      const float r2 = dot(d, d);
      if (in_gb_range<HasCutoff>(r2, pi, pj, g.rc2)) {
        const float BB = Bi * Bj, x = r2 / (4.f * BB), ex = expf(-x);
        const float invF = rsqrtf(r2 + BB * ex), kqq = (float)g.k * pi.w * pj.w;
        const float prefactor = kqq * invF * invF * invF;
        const float db = 0.5f * prefactor * ex * (1.f + x);
        di += db * Bj;
        dj += db * Bi;
        const float w = -prefactor * (1.f - 0.25f * ex);
        fi.x += w * d.x; fi.y += w * d.y; fi.z += w * d.z;
        fj.x -= w * d.x; fj.y -= w * d.y; fj.z -= w * d.z;
        if constexpr (WithEnergy) e += (double)(-kqq * (invF - (float)g.invRc));
      }
    }
    pj = rotate(pj, src);
    Bj = __shfl_sync(kWarpMask, Bj, src);
    fj = rotate(fj, src);
    dj = __shfl_sync(kWarpMask, dj, src);
  }
  if (i < g.n) {
    atomicAdd(dEdB + i, (GbAccum)di);
    add_gb_force(force, i, g.n, fi);
  }
  if (tile.j < g.n) {
    atomicAdd(dEdB + tile.j, (GbAccum)dj);
    add_gb_force(force, tile.j, g.n, fj);
  }
  if constexpr (WithEnergy) {
    for (int m = kTile / 2; m > 0; m /= 2) e += __shfl_xor_sync(kWarpMask, e, m);
    if (tile.lane == 0) atomicAdd(energy, e * kKjToKcal);
  }
}

__global__ void gb_chain_prep_kernel(int n, const GbAccum* __restrict__ dEdB, const float* __restrict__ dBdI,
                                     float* dEdI) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dEdI[i] = (float)(dEdB[i] * dBdI[i]);
}

template <bool HasCutoff>
__global__ void gb_chain_tile_kernel(GbDev g, long long tiles, const float4* __restrict__ posQ,
                                     const float2* __restrict__ radii, const float* __restrict__ dEdI, float* force) {
  const Tile tile = warp_tile(tiles);
  const int i = tile.i;
  if (i < 0) return;
  const float4 pi = i < g.n ? posQ[i] : float4{};
  const float2 ai = i < g.n ? radii[i] : float2{};
  const float wi = i < g.n ? dEdI[i] : 0.f;
  float4 pj = tile.j < g.n ? posQ[tile.j] : float4{};
  float2 aj = tile.j < g.n ? radii[tile.j] : float2{};
  float wj = tile.j < g.n ? dEdI[tile.j] : 0.f;
  float3 fi{}, fj{};
  const int src = (tile.lane + 1) & (kTile - 1);
  for (int step = 0; step < kTile; ++step) {
    const int j = tile.jBase + ((tile.lane + step) & (kTile - 1));
    if (i < g.n && j < g.n && i < j) {
      const float3 d = separation_nm(pi, pj);
      const float r2 = dot(d, d);
      if (r2 > 0.f && in_gb_range<HasCutoff>(r2, pi, pj, g.rc2)) {
        const float ir = rsqrtf(r2), r = r2 * ir;
        const float di = born_pair<true>(r, ir, ai.x, aj.y);
        const float dj = born_pair<true>(r, ir, aj.x, ai.y);
        const float w = -ir * (wi * di + wj * dj);
        fi.x += w * d.x; fi.y += w * d.y; fi.z += w * d.z;
        fj.x -= w * d.x; fj.y -= w * d.y; fj.z -= w * d.z;
      }
    }
    pj = rotate(pj, src);
    aj = rotate(aj, src);
    wj = __shfl_sync(kWarpMask, wj, src);
    fj = rotate(fj, src);
  }
  if (i < g.n) add_gb_force(force, i, g.n, fi);
  if (tile.j < g.n) add_gb_force(force, tile.j, g.n, fj);
}

}  // namespace

GbForce::GbForce(const GbParams& p, bool deterministic)
    : n_((int)p.charge.size()), p_(p), deterministic_(deterministic) {
  if (p.model != 1 && p.model != 2) fail("implicit solvent: unsupported GB model");
  if (deterministic_) {
    q_.upload(p.charge);
    or_.upload(p.offsetRadius);
    sr_.upload(p.scaledRadius);
    B_.resize(n_);
    dBdI_.resize(n_);
    dEdB_.resize(n_);
  } else {
    std::vector<float> charge(p.charge.begin(), p.charge.end());
    std::vector<float2> radii(n_);
    for (int i = 0; i < n_; ++i) radii[i] = make_float2((float)p.offsetRadius[i], (float)p.scaledRadius[i]);
    charge_.upload(charge);
    radii_.upload(radii);
    posQ_.resize(n_);
    radius_.resize(n_);
    derivative_.resize(n_);
    integral_.resize(n_);
  }
  log_printf("# Implicit solvent: GB %s, solute/solvent dielectric %.3g/%.3g, cutoff %s, %d atoms\n",
              p.model == 1 ? "HCT" : "OBC", p.soluteDielectric, p.solventDielectric,
              p.cutoff > 0 ? (std::to_string(p.cutoff * 10) + " A").c_str() : "none", n_);
}

void GbForce::compute(const float4* pos, float* force, double* energy, bool withEnergy, cudaStream_t s) {
  GbDev g{n_, p_.model, p_.alpha, p_.beta, p_.gamma,
          138.935485 * (1.0 / p_.soluteDielectric - 1.0 / p_.solventDielectric), p_.saEnergy, p_.probe, p_.offset,
          p_.cutoff > 0 ? p_.cutoff * p_.cutoff : 0.0, p_.cutoff > 0 ? 1.0 / p_.cutoff : 0.0};
  const int b = blocks_for(n_, kThreads);
  if (deterministic_) {
    born_kernel<<<b, kThreads, 0, s>>>(g, pos, or_.data(), sr_.data(), B_.data(), dBdI_.data());
    gb_energy_kernel<<<b, kThreads, 0, s>>>(g, pos, q_.data(), or_.data(), B_.data(), dEdB_.data(), force, energy,
                                            withEnergy);
    gb_chain_kernel<<<b, kThreads, 0, s>>>(g, pos, or_.data(), sr_.data(), dEdB_.data(), dBdI_.data(), force);
  } else {
    const long long tiles = (long long)blocks_for(n_, kTile) * (blocks_for(n_, kTile) + 1) / 2;
    const int warps = tiles < 128 ? 1 : kThreads / kTile;
    const long long blocks = (tiles + warps - 1) / warps;
    if (blocks > INT_MAX) fail("implicit solvent: too many pair tiles");
    const int threads = warps * kTile;
    gb_prepare_kernel<<<b, kThreads, 0, s>>>(n_, pos, charge_.data(), posQ_.data(), integral_.data());
    const auto born = g.rc2 > 0 ? born_tile_kernel<true> : born_tile_kernel<false>;
    born<<<blocks, threads, 0, s>>>(g, tiles, posQ_.data(), radii_.data(), integral_.data());
    const auto finalize = withEnergy ? born_finalize_kernel<true> : born_finalize_kernel<false>;
    finalize<<<b, kThreads, 0, s>>>(g, posQ_.data(), radii_.data(), radius_.data(), derivative_.data(),
                                    integral_.data(), energy);
    const auto direct = g.rc2 > 0
        ? (withEnergy ? gb_energy_tile_kernel<true, true> : gb_energy_tile_kernel<true, false>)
        : (withEnergy ? gb_energy_tile_kernel<false, true> : gb_energy_tile_kernel<false, false>);
    direct<<<blocks, threads, 0, s>>>(g, tiles, posQ_.data(), radius_.data(), integral_.data(), force, energy);
    // Reuse the radius after the direct pass for dE/dI.
    gb_chain_prep_kernel<<<b, kThreads, 0, s>>>(n_, integral_.data(), derivative_.data(), radius_.data());
    const auto chain = g.rc2 > 0 ? gb_chain_tile_kernel<true> : gb_chain_tile_kernel<false>;
    chain<<<blocks, threads, 0, s>>>(g, tiles, posQ_.data(), radii_.data(), radius_.data(), force);
  }
  CUDA_CHECK_LAUNCH();
}

}  // namespace acemd
