#include "constraints.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <type_traits>

#include <curand_kernel.h>

namespace acemd {
namespace {

constexpr int kMaxIter = 100;     // SHAKE_ITER_MAX
constexpr double kTol = 1e-6;     // SHAKE_ERRTOL_BOND
// M-SHAKE iterations after the tolerance test passes. Stopping exactly at the tolerance leaves a one-sided residual
// (the unconstrained drift always stretches bonds outward), which drains energy: NVE dhfr at 3 fs drifted
// -1.4 K/ns with 0 and +0.1 K/ns with 1 (ACEMD 4/OpenMM: -0.6 K/ns), for ~0.5% of the step time.
__constant__ int cExtraIter = 1;  // ACEMD_SHAKE_EXTRA overrides
constexpr int kThreads = 64;

// Cluster layouts with compile-time indices (as ACEMD's per-order kernels). Constraint k joins
// local atoms A(k) and B(k): hydrogen group with NC hydrogens: (0, k+1); water: O-H1, O-H2, H1-H2.
template <int NC, bool W>
struct Layout {
  static constexpr int kAtoms = W ? 3 : NC + 1;
  __device__ static constexpr int A(int k) { return W ? (k == 2 ? 1 : 0) : 0; }
  __device__ static constexpr int B(int k) { return W ? (k == 0 ? 1 : 2) : k + 1; }
  // M-SHAKE mass coupling: (d(Ak,Al) - d(Ak,Bl)) w(Ak) + (d(Bk,Bl) - d(Bk,Al)) w(Bk)
  __device__ static float coupling(int k, int l, const float* w) {
    return ((A(k) == A(l)) - (A(k) == B(l))) * w[A(k)] + ((B(k) == B(l)) - (B(k) == A(l))) * w[B(k)];
  }
};

// Inverse of a small matrix by Gauss-Jordan; N is a compile-time constant so all stays in registers.
template <int N>
__device__ __forceinline__ bool invert(float m[N][N]) {
  float inv[N][N];
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int j = 0; j < N; ++j) inv[i][j] = i == j ? 1.0f : 0.0f;
#pragma unroll
  for (int c = 0; c < N; ++c) {
    float p = m[c][c];
    if (p == 0.0f) return false;  // M-SHAKE matrices are diagonally dominant: no pivoting needed
    float d = 1.0f / p;
#pragma unroll
    for (int j = 0; j < N; ++j) { m[c][j] *= d; inv[c][j] *= d; }
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (r != c) {
        float f = m[r][c];
#pragma unroll
        for (int j = 0; j < N; ++j) { m[r][j] -= f * m[c][j]; inv[r][j] -= f * inv[c][j]; }
      }
  }
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int j = 0; j < N; ++j) m[i][j] = inv[i][j];
  return true;
}

template <int NC, bool W>
__device__ __forceinline__ void mshake_positions(const ConstraintCluster& c, float4* pos, const float4* __restrict__ oldPos,
                                 float4* vel, float dt, int* failed) {
  using L = Layout<NC, W>;
  constexpr int NA = L::kAtoms;
  int atom[NA];
  float w[NA], d2[NC];
  // New positions relative to the cluster's first unconstrained atom, in float: relative
  // coordinates (~1 A) resolve ~1e-7 A, enough for the 1e-6 tolerance (ACEMD used double absolute
  // positions; FP64 is slow on consumer GPUs).
  float3 x[NA];
  float4 x0[NA];  // unconstrained positions
  float3 rold[NC];
#pragma unroll
  for (int i = 0; i < NA; ++i) {
    atom[i] = c.atom[i];
    x0[i] = pos[atom[i]];
    x[i] = make_float3(x0[i].x - x0[0].x, x0[i].y - x0[0].y, x0[i].z - x0[0].z);
    w[i] = vel[atom[i]].w;
  }
#pragma unroll
  for (int k = 0; k < NC; ++k) {
    d2[k] = c.d2[k];
    rold[k] = sub(oldPos[atom[L::A(k)]], oldPos[atom[L::B(k)]]);
  }
  // A_kl = coupling(k,l) (r_new,k . r_old,l), built once
  float A[NC][NC];
#pragma unroll
  for (int k = 0; k < NC; ++k) {
    float3 rk = sub(x0[L::A(k)], x0[L::B(k)]);
#pragma unroll
    for (int l = 0; l < NC; ++l) A[k][l] = L::coupling(k, l, w) * dot(rk, rold[l]);
  }
  if (!invert<NC>(A)) { atomicAdd(failed, 1); return; }
  int iter = 0, extra = 0;
  for (; iter < kMaxIter; ++iter) {
    float err[NC];
    bool done = true;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      float rx = x[L::A(k)].x - x[L::B(k)].x, ry = x[L::A(k)].y - x[L::B(k)].y, rz = x[L::A(k)].z - x[L::B(k)].z;
      err[k] = (float)(rx * rx + ry * ry + rz * rz - d2[k]);
      if (W) done &= fabsf(err[k]) / d2[k] <= (float)kTol;  // water kernel: each bond
      else sum += fabsf(err[k]) / (2.0f * d2[k]);           // hydrogen-group kernels: summed
    }
    if (!W) done = sum <= (float)kTol;
    if (done && extra++ >= cExtraIter) break;
    // lambda = A^-1 err / (4 dt^2);  x_A -= 2 dt^2 w_A lambda r_old ;  x_B += 2 dt^2 w_B lambda r_old
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      float lam = 0.0f;
#pragma unroll
      for (int l = 0; l < NC; ++l) lam += A[k][l] * err[l];
      float half = 0.5f * lam;  // 2 dt^2 * lam / (4 dt^2)
      float fa = half * w[L::A(k)], fb = half * w[L::B(k)];
      x[L::A(k)].x -= fa * rold[k].x; x[L::A(k)].y -= fa * rold[k].y; x[L::A(k)].z -= fa * rold[k].z;
      x[L::B(k)].x += fb * rold[k].x; x[L::B(k)].y += fb * rold[k].y; x[L::B(k)].z += fb * rold[k].z;
    }
  }
  if (iter == kMaxIter) { atomicAdd(failed, 1); return; }
  const float invDt = 1.0f / dt;
#pragma unroll
  for (int i = 0; i < NA; ++i) {
    // displacement by the constraints, from relative coordinates (precise)
    const float3 d = make_float3(x[i].x - (x0[i].x - x0[0].x), x[i].y - (x0[i].y - x0[0].y),
                                 x[i].z - (x0[i].z - x0[0].z));
    float4 v = vel[atom[i]];
    v.x += d.x * invDt; v.y += d.y * invDt; v.z += d.z * invDt;
    vel[atom[i]] = v;
    pos[atom[i]] = make_float4(x0[i].x + d.x, x0[i].y + d.y, x0[i].z + d.z, x0[i].w);
  }
}

template <int NC, bool W>
__device__ void mshake_velocities(const ConstraintCluster& c, const float4* __restrict__ pos, float4* vel,
                                  int* failed) {
  using L = Layout<NC, W>;
  constexpr int NA = L::kAtoms;
  int atom[NA];
  float w[NA];
  float3 v[NA], r[NC];
#pragma unroll
  for (int i = 0; i < NA; ++i) {
    atom[i] = c.atom[i];
    float4 vi = vel[atom[i]];
    v[i] = make_float3(vi.x, vi.y, vi.z);
    w[i] = vi.w;
  }
#pragma unroll
  for (int k = 0; k < NC; ++k) r[k] = sub(pos[atom[L::A(k)]], pos[atom[L::B(k)]]);
  float A[NC][NC];
#pragma unroll
  for (int k = 0; k < NC; ++k)
#pragma unroll
    for (int l = 0; l < NC; ++l) A[k][l] = L::coupling(k, l, w) * dot(r[k], r[l]);
  if (!invert<NC>(A)) { atomicAdd(failed, 1); return; }
  // ACEMD's absolute tolerance (1e-6) is meant for velocities of order 1 A/AKMA; scale it with the
  // magnitude of the vectors being projected so the same step also works on forces (minimiser).
  float tol = (float)kTol;
#pragma unroll
  for (int k = 0; k < NC; ++k) {
    float3 dv = make_float3(v[L::A(k)].x - v[L::B(k)].x, v[L::A(k)].y - v[L::B(k)].y, v[L::A(k)].z - v[L::B(k)].z);
    tol = fmaxf(tol, (float)kTol * sqrtf(dot(dv, dv) * dot(r[k], r[k])));
  }
  int iter = 0;
  for (; iter < kMaxIter; ++iter) {
    float b[NC];
    bool done = true;
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      float3 dv = make_float3(v[L::A(k)].x - v[L::B(k)].x, v[L::A(k)].y - v[L::B(k)].y, v[L::A(k)].z - v[L::B(k)].z);
      b[k] = dot(dv, r[k]);
      done &= fabsf(b[k]) <= tol;
    }
    if (done) break;
    // mu = A^-1 b ;  v_A -= w_A mu r ;  v_B += w_B mu r
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      float mu = 0.0f;
#pragma unroll
      for (int l = 0; l < NC; ++l) mu += A[k][l] * b[l];
      float fa = w[L::A(k)] * mu, fb = w[L::B(k)] * mu;
      v[L::A(k)].x -= fa * r[k].x; v[L::A(k)].y -= fa * r[k].y; v[L::A(k)].z -= fa * r[k].z;
      v[L::B(k)].x += fb * r[k].x; v[L::B(k)].y += fb * r[k].y; v[L::B(k)].z += fb * r[k].z;
    }
  }
  if (iter == kMaxIter) { atomicAdd(failed, 1); return; }
#pragma unroll
  for (int i = 0; i < NA; ++i) vel[atom[i]] = make_float4(v[i].x, v[i].y, v[i].z, w[i]);
}

// ---------------------------------------------------------------- SETTLE (rigid water)
//
// Positions: analytic SETTLE (Miyamoto & Kollman, J Comput Chem 13, 952 (1992)); identical to
// fully converged SHAKE. Worked in coordinates relative to the old oxygen position. Masses are
// per water (inverse masses from vel.w), so hydrogen mass repartitioning is honoured.
__device__ __forceinline__ void settle_positions(const ConstraintCluster& c, float4* pos, const float4* __restrict__ oldPos,
                                 float4* vel, float dt, int* failed) {
  const int iO = c.atom[0], iH1 = c.atom[1], iH2 = c.atom[2];
  const float4 o0 = oldPos[iO];
  const float3 b0 = sub(oldPos[iH1], o0), c0 = sub(oldPos[iH2], o0);  // old O->H vectors
  const float4 pO = pos[iO], pH1 = pos[iH1], pH2 = pos[iH2];          // unconstrained new positions
  float3 a1 = sub(pO, o0), b1 = sub(pH1, o0), c1 = sub(pH2, o0);
  const float mO = 1.0f / vel[iO].w, mH = 0.5f * (1.0f / vel[iH1].w + 1.0f / vel[iH2].w);
  const float wohh = mO + 2.0f * mH;
  const float dOH = sqrtf(c.d2[0]), dHH = sqrtf(c.d2[2]);
  const float rc = 0.5f * dHH;
  const float h = sqrtf(dOH * dOH - rc * rc);
  const float ra = 2.0f * mH * h / wohh, rb = h - ra;
  // centre of mass of the new positions
  float3 com = make_float3((mO * a1.x + mH * (b1.x + c1.x)) / wohh, (mO * a1.y + mH * (b1.y + c1.y)) / wohh,
                           (mO * a1.z + mH * (b1.z + c1.z)) / wohh);
  a1 = make_float3(a1.x - com.x, a1.y - com.y, a1.z - com.z);
  b1 = make_float3(b1.x - com.x, b1.y - com.y, b1.z - com.z);
  c1 = make_float3(c1.x - com.x, c1.y - com.y, c1.z - com.z);
  // local frame: z normal to the old plane, x along a1 x z
  float3 ez = cross(b0, c0), ex = cross(a1, ez), ey = cross(ez, ex);
  ex = scale(ex, rsqrtf(dot(ex, ex)));
  ey = scale(ey, rsqrtf(dot(ey, ey)));
  ez = scale(ez, rsqrtf(dot(ez, ez)));
  const float xb0d = dot(ex, b0), yb0d = dot(ey, b0), xc0d = dot(ex, c0), yc0d = dot(ey, c0);
  const float za1d = dot(ez, a1);
  const float xb1d = dot(ex, b1), yb1d = dot(ey, b1), zb1d = dot(ez, b1);
  const float xc1d = dot(ex, c1), yc1d = dot(ey, c1), zc1d = dot(ez, c1);
  const float sinphi = za1d / ra;
  const float cos2phi = 1.0f - sinphi * sinphi;
  if (cos2phi <= 0.0f) { atomicAdd(failed, 1); return; }
  const float cosphi = sqrtf(cos2phi);
  const float sinpsi = (zb1d - zc1d) / (dHH * cosphi);
  const float cos2psi = 1.0f - sinpsi * sinpsi;
  if (cos2psi <= 0.0f) { atomicAdd(failed, 1); return; }
  const float cospsi = sqrtf(cos2psi);
  const float ya2d = ra * cosphi, xb2d = -rc * cospsi;
  const float t1 = -rb * cosphi, t2 = rc * sinpsi * sinphi;
  const float yb2d = t1 - t2, yc2d = t1 + t2;
  const float alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
  const float beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
  const float gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
  const float al2be2 = alpha * alpha + beta * beta;
  const float disc = al2be2 - gamma * gamma;
  if (disc <= 0.0f) { atomicAdd(failed, 1); return; }
  const float sinthe = (alpha * gamma - beta * sqrtf(disc)) / al2be2;
  const float costhe = sqrtf(1.0f - sinthe * sinthe);
  // rotated positions in the local frame, then back
  const float3 a3d = make_float3(-ya2d * sinthe, ya2d * costhe, za1d);
  const float3 b3d = make_float3(xb2d * costhe - yb2d * sinthe, xb2d * sinthe + yb2d * costhe, zb1d);
  const float3 c3d = make_float3(-xb2d * costhe - yc2d * sinthe, -xb2d * sinthe + yc2d * costhe, zc1d);
  // Constraint displacement from the centre-of-mass-relative coordinates (~1 A, precise), not as a difference of
  // absolute positions: the ~1e-3 A correction would lose ~4e-6 A to float cancellation each step, which drains
  // energy (NVE drift) as an inexact M-SHAKE does.
  auto disp = [&](float3 d, float3 r) {
    return make_float3(ex.x * d.x + ey.x * d.y + ez.x * d.z - r.x, ex.y * d.x + ey.y * d.y + ez.y * d.z - r.y,
                       ex.z * d.x + ey.z * d.y + ez.z * d.z - r.z);
  };
  const float3 dO = disp(a3d, a1), dH1 = disp(b3d, b1), dH2 = disp(c3d, c1);
  const float invDt = 1.0f / dt;
  auto apply = [&](int i, float4 p, float3 d) {
    float4 v = vel[i];
    v.x += d.x * invDt; v.y += d.y * invDt; v.z += d.z * invDt;
    vel[i] = v;
    pos[i] = make_float4(p.x + d.x, p.y + d.y, p.z + d.z, p.w);
  };
  apply(iO, pO, dO);
  apply(iH1, pH1, dH1);
  apply(iH2, pH2, dH2);
}

// Double-precision SETTLE (experiment: ACEMD_WATER_SETTLE=2)
using D3 = double3;
__device__ __forceinline__ D3 dsub(float4 a, float4 b) { return make_double3((double)a.x - b.x, (double)a.y - b.y, (double)a.z - b.z); }
__device__ __forceinline__ D3 dcross(D3 a, D3 b) { return make_double3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }
__device__ __forceinline__ double ddot(D3 a, D3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ __forceinline__ D3 dscale(D3 a, double s) { return make_double3(a.x*s, a.y*s, a.z*s); }
__device__ __forceinline__ void settle_positions_f64(const ConstraintCluster& c, float4* pos, const float4* __restrict__ oldPos,
                                 float4* vel, double dt, int* failed) {
  const int iO = c.atom[0], iH1 = c.atom[1], iH2 = c.atom[2];
  const float4 o0 = oldPos[iO];
  const D3 b0 = dsub(oldPos[iH1], o0), c0 = dsub(oldPos[iH2], o0);  // old O->H vectors
  const float4 pO = pos[iO], pH1 = pos[iH1], pH2 = pos[iH2];          // unconstrained new positions
  D3 a1 = dsub(pO, o0), b1 = dsub(pH1, o0), c1 = dsub(pH2, o0);
  const double mO = 1.0 / vel[iO].w, mH = 0.5 * (1.0 / vel[iH1].w + 1.0 / vel[iH2].w);
  const double wohh = mO + 2.0 * mH;
  const double dOH = sqrt(c.d2[0]), dHH = sqrt(c.d2[2]);
  const double rc = 0.5 * dHH;
  const double h = sqrt(dOH * dOH - rc * rc);
  const double ra = 2.0 * mH * h / wohh, rb = h - ra;
  // centre of mass of the new positions
  D3 com = make_double3((mO * a1.x + mH * (b1.x + c1.x)) / wohh, (mO * a1.y + mH * (b1.y + c1.y)) / wohh,
                           (mO * a1.z + mH * (b1.z + c1.z)) / wohh);
  a1 = make_double3(a1.x - com.x, a1.y - com.y, a1.z - com.z);
  b1 = make_double3(b1.x - com.x, b1.y - com.y, b1.z - com.z);
  c1 = make_double3(c1.x - com.x, c1.y - com.y, c1.z - com.z);
  // local frame: z normal to the old plane, x along a1 x z
  D3 ez = dcross(b0, c0), ex = dcross(a1, ez), ey = dcross(ez, ex);
  ex = dscale(ex, rsqrt(ddot(ex, ex)));
  ey = dscale(ey, rsqrt(ddot(ey, ey)));
  ez = dscale(ez, rsqrt(ddot(ez, ez)));
  const double xb0d = ddot(ex, b0), yb0d = ddot(ey, b0), xc0d = ddot(ex, c0), yc0d = ddot(ey, c0);
  const double za1d = ddot(ez, a1);
  const double xb1d = ddot(ex, b1), yb1d = ddot(ey, b1), zb1d = ddot(ez, b1);
  const double xc1d = ddot(ex, c1), yc1d = ddot(ey, c1), zc1d = ddot(ez, c1);
  const double sinphi = za1d / ra;
  const double cos2phi = 1.0 - sinphi * sinphi;
  if (cos2phi <= 0.0) { atomicAdd(failed, 1); return; }
  const double cosphi = sqrt(cos2phi);
  const double sinpsi = (zb1d - zc1d) / (dHH * cosphi);
  const double cos2psi = 1.0 - sinpsi * sinpsi;
  if (cos2psi <= 0.0) { atomicAdd(failed, 1); return; }
  const double cospsi = sqrt(cos2psi);
  const double ya2d = ra * cosphi, xb2d = -rc * cospsi;
  const double t1 = -rb * cosphi, t2 = rc * sinpsi * sinphi;
  const double yb2d = t1 - t2, yc2d = t1 + t2;
  const double alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
  const double beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
  const double gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
  const double al2be2 = alpha * alpha + beta * beta;
  const double disc = al2be2 - gamma * gamma;
  if (disc <= 0.0) { atomicAdd(failed, 1); return; }
  const double sinthe = (alpha * gamma - beta * sqrt(disc)) / al2be2;
  const double costhe = sqrt(1.0 - sinthe * sinthe);
  // rotated positions in the local frame, then back
  const D3 a3d = make_double3(-ya2d * sinthe, ya2d * costhe, za1d);
  const D3 b3d = make_double3(xb2d * costhe - yb2d * sinthe, xb2d * sinthe + yb2d * costhe, zb1d);
  const D3 c3d = make_double3(-xb2d * costhe - yc2d * sinthe, -xb2d * sinthe + yc2d * costhe, zc1d);
  // Constraint displacement from the centre-of-mass-relative coordinates (~1 A, precise), not as a difference of
  // absolute positions: the ~1e-3 A correction would lose ~4e-6 A to double cancellation each step, which drains
  // energy (NVE drift) as an inexact M-SHAKE does.
  auto disp = [&](D3 d, D3 r) {
    return make_double3(ex.x * d.x + ey.x * d.y + ez.x * d.z - r.x, ex.y * d.x + ey.y * d.y + ez.y * d.z - r.y,
                       ex.z * d.x + ey.z * d.y + ez.z * d.z - r.z);
  };
  const D3 dO = disp(a3d, a1), dH1 = disp(b3d, b1), dH2 = disp(c3d, c1);
  const double invDt = 1.0 / dt;
  auto apply = [&](int i, float4 p, D3 d) {
    float4 v = vel[i];
    v.x += (float)(d.x * invDt); v.y += (float)(d.y * invDt); v.z += (float)(d.z * invDt);
    vel[i] = v;
    pos[i] = make_float4((float)(p.x + d.x), (float)(p.y + d.y), (float)(p.z + d.z), p.w);
  };
  apply(iO, pO, dO);
  apply(iH1, pH1, dH1);
  apply(iH2, pH2, dH2);
}

// Velocities: SETTLE's analytic step, i.e. the 3x3 system for the multipliers of the three
// bond directions solved directly (no iteration).
__device__ void settle_velocities(const ConstraintCluster& c, const float4* __restrict__ pos, float4* vel,
                                  int* failed) {
  using L = Layout<3, true>;
  static_assert(L::kAtoms == 3, "water has three atoms");
  int atom[3] = {c.atom[0], c.atom[1], c.atom[2]};
  float w[3];
  float3 v[3], r[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    float4 vi = vel[atom[i]];
    v[i] = make_float3(vi.x, vi.y, vi.z);
    w[i] = vi.w;
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) r[k] = sub(pos[atom[L::A(k)]], pos[atom[L::B(k)]]);
  float A[3][3], b[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float3 dv = make_float3(v[L::A(k)].x - v[L::B(k)].x, v[L::A(k)].y - v[L::B(k)].y, v[L::A(k)].z - v[L::B(k)].z);
    b[k] = dot(dv, r[k]);
#pragma unroll
    for (int l = 0; l < 3; ++l) A[k][l] = L::coupling(k, l, w) * dot(r[k], r[l]);
  }
  if (!invert<3>(A)) { atomicAdd(failed, 1); return; }
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float mu = A[k][0] * b[0] + A[k][1] * b[1] + A[k][2] * b[2];
    float fa = w[L::A(k)] * mu, fb = w[L::B(k)] * mu;
    v[L::A(k)].x -= fa * r[k].x; v[L::A(k)].y -= fa * r[k].y; v[L::A(k)].z -= fa * r[k].z;
    v[L::B(k)].x += fb * r[k].x; v[L::B(k)].y += fb * r[k].y; v[L::B(k)].z += fb * r[k].z;
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) vel[atom[i]] = make_float4(v[i].x, v[i].y, v[i].z, w[i]);
}

// Clusters are sorted by kind (water, then hydrogen groups with 1..4 hydrogens); one launch per
// phase dispatches on the kind of each thread's cluster.
struct KindRanges {
  int first[6];
};

__device__ __forceinline__ int kind_of(const KindRanges& r, int t) {
  int k = 0;
  while (k < 4 && t >= r.first[k + 1]) ++k;
  return k;
}

__global__ void positions_kernel(KindRanges r, int waterMshake, const ConstraintCluster* __restrict__ clusters,
                                 float4* pos, const float4* __restrict__ oldPos, float4* vel, float dt, int* failed) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= r.first[5]) return;
  const ConstraintCluster& c = clusters[t];
  switch (kind_of(r, t)) {
    case 0:
      if (waterMshake > 0) mshake_positions<3, true>(c, pos, oldPos, vel, dt, failed);
      else if (waterMshake < 0) settle_positions_f64(c, pos, oldPos, vel, dt, failed);
      else settle_positions(c, pos, oldPos, vel, dt, failed);
      break;
    case 1: mshake_positions<1, false>(c, pos, oldPos, vel, dt, failed); break;
    case 2: mshake_positions<2, false>(c, pos, oldPos, vel, dt, failed); break;
    case 3: mshake_positions<3, false>(c, pos, oldPos, vel, dt, failed); break;
    default: mshake_positions<4, false>(c, pos, oldPos, vel, dt, failed); break;
  }
}

// The same constrained drift as kick_drift followed by positions(), with each
// disjoint molecular cluster held locally so no unconstrained intermediate is stored.
__device__ __forceinline__ float3 middle_kick_drift(int a, float4& v, float4 f, float dt, const MiddleParams& m) {
  // full kick, half drift, Ornstein-Uhlenbeck step, half drift (unconstrained); returns the displacement
  const float k = dt * v.w;
  v.x += k * f.x; v.y += k * f.y; v.z += k * f.z;
  const float h = 0.5f * dt;
  float3 d = make_float3(h * v.x, h * v.y, h * v.z);
  curandStatePhilox4_32_10_t st;
  curand_init(m.seed, (unsigned long long)a, (*m.step) * 4ull, &st);
  const float4 xi = curand_normal4(&st);
  const float sig = sqrtf((1.0f - m.a * m.a) * m.kT * v.w);
  v.x = m.a * v.x + sig * xi.x; v.y = m.a * v.y + sig * xi.y; v.z = m.a * v.z + sig * xi.z;
  d.x += h * v.x; d.y += h * v.y; d.z += h * v.z;
  return d;
}

template <int NC, bool W>
__device__ __forceinline__ void constrain_cluster(ConstraintCluster& local, int waterMshake, float4* x, const float4* old,
                                                  float4* v, float dt, int* failed) {
  if constexpr (W) {
    if (waterMshake > 0) mshake_positions<3,true>(local,x,old,v,dt,failed);
    else if (waterMshake < 0) settle_positions_f64(local,x,old,v,dt,failed);
    else settle_positions(local,x,old,v,dt,failed);
  } else mshake_positions<NC,false>(local,x,old,v,dt,failed);
}

template <int NC, bool W>
__device__ __forceinline__ void drift_cluster(const ConstraintCluster& c, int waterMshake,
                                             float4* pos, float4* posLo, float4* vel, const float4* force,
                                             float dt, int* failed, const MiddleParams& m) {
  constexpr int NA = Layout<NC,W>::kAtoms;
  // Positions in the cluster frame, relative to atom 0's (hi + lo): ~1 A values resolve ~1e-7 A, so the constraint
  // geometry and the displacements keep full float precision (and the mixed-precision lo words enter exactly).
  float4 x[NA], old[NA], v[NA], hi[NA], lo[NA];
  ConstraintCluster local = c;
#pragma unroll
  for (int i=0;i<NA;++i) {
    const int a=c.atom[i];
    hi[i]=pos[a];
    lo[i]=posLo ? posLo[a] : make_float4(0.f,0.f,0.f,0.f);
    v[i]=vel[a];
    const float4 f=force[a];
    local.atom[i]=i;
    const float k=(m.on ? 1.0f : 0.5f)*dt*v[i].w;  // LangevinMiddle: full kick; velocity Verlet: half kick
    v[i].x+=k*f.x;v[i].y+=k*f.y;v[i].z+=k*f.z;
  }
#pragma unroll
  for (int i=0;i<NA;++i) {
    old[i]=make_float4((hi[i].x-hi[0].x)+(lo[i].x-lo[0].x), (hi[i].y-hi[0].y)+(lo[i].y-lo[0].y),
                       (hi[i].z-hi[0].z)+(lo[i].z-lo[0].z), hi[i].w);
    if (!m.on) x[i]=make_float4(old[i].x+dt*v[i].x, old[i].y+dt*v[i].y, old[i].z+dt*v[i].z, old[i].w);
  }
  if (m.on) {
    // LangevinMiddle as OpenMM (ReferenceLangevinMiddleDynamics): constrain the kicked velocities, half drift,
    // Ornstein-Uhlenbeck step, half drift, then one position constraint relative to x(t) whose correction / dt is
    // added to the post-O velocity.
    if constexpr (W) {
      if (waterMshake > 0) mshake_velocities<3,true>(local,old,v,failed);
      else settle_velocities(local,old,v,failed);
    } else mshake_velocities<NC,false>(local,old,v,failed);
    const float h=0.5f*dt;
#pragma unroll
    for (int i=0;i<NA;++i) {
      curandStatePhilox4_32_10_t st;
      curand_init(m.seed,(unsigned long long)c.atom[i],(*m.step)*4ull,&st);
      const float4 xi=curand_normal4(&st);
      const float4 v1=v[i];
      const float sig=sqrtf((1.0f-m.a*m.a)*m.kT*v[i].w);
      v[i].x=m.a*v1.x+sig*xi.x; v[i].y=m.a*v1.y+sig*xi.y; v[i].z=m.a*v1.z+sig*xi.z;
      x[i]=make_float4(old[i].x+h*(v1.x+v[i].x), old[i].y+h*(v1.y+v[i].y), old[i].z+h*(v1.z+v[i].z), old[i].w);
    }
  }
  constrain_cluster<NC,W>(local,waterMshake,x,old,v,dt,failed);
#pragma unroll
  for (int i=0;i<NA;++i) {
    const int a=c.atom[i];
    const float dx=x[i].x-old[i].x, dy=x[i].y-old[i].y, dz=x[i].z-old[i].z;
    if (posLo) { ff_add3(hi[i],lo[i],dx,dy,dz); posLo[a]=lo[i]; }
    else { hi[i].x+=dx; hi[i].y+=dy; hi[i].z+=dz; }
    pos[a]=hi[i];
    vel[a]=v[i];
  }
}

__global__ void drift_positions_kernel(KindRanges r, int waterMshake,
                                       const ConstraintCluster* __restrict__ clusters,
                                       int freeBase, int nFree, const int* __restrict__ freeAtoms,
                                       float4* pos, float4* posLo, float4* vel, const float4* force,
                                       float dt, int* failed, unsigned long long* step, int* resetFlag, MiddleParams m) {
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t==0) { if (!m.on) *step += 1; if (resetFlag) *resetFlag = 0; }
  if(t>=r.first[5]) {
    if(t>=freeBase && t<freeBase+nFree) {
      const int a=freeAtoms[t-freeBase];
      float4 p=pos[a],v=vel[a];
      const float4 f=force[a];
      float3 d;
      if (m.on) d=middle_kick_drift(a,v,f,dt,m);
      else {
        const float k=.5f*dt*v.w;
        v.x+=k*f.x;v.y+=k*f.y;v.z+=k*f.z;
        d=make_float3(dt*v.x,dt*v.y,dt*v.z);
      }
      if (posLo) { float4 l=posLo[a]; ff_add3(p,l,d.x,d.y,d.z); posLo[a]=l; }
      else { p.x+=d.x;p.y+=d.y;p.z+=d.z; }
      pos[a]=p;vel[a]=v;
    }
    return;
  }
  const ConstraintCluster& c=clusters[t];
  switch(kind_of(r,t)) {
    case 0:drift_cluster<3,true>(c,waterMshake,pos,posLo,vel,force,dt,failed,m);break;
    case 1:drift_cluster<1,false>(c,waterMshake,pos,posLo,vel,force,dt,failed,m);break;
    case 2:drift_cluster<2,false>(c,waterMshake,pos,posLo,vel,force,dt,failed,m);break;
    case 3:drift_cluster<3,false>(c,waterMshake,pos,posLo,vel,force,dt,failed,m);break;
    default:drift_cluster<4,false>(c,waterMshake,pos,posLo,vel,force,dt,failed,m);break;
  }
}

// Keep the high position words through the solve. For mixed NVE, reread
// the low words at write-back to shorten their lifetime. The clusters own
// disjoint atoms, and each thread reads the old word before writing it.
template <int NC, bool Water, bool Middle, bool Mixed>
__device__ __forceinline__ void drift_cluster_fast(const ConstraintCluster& cluster, float4* pos,
                                                  float4* posLo, float4* vel, const float4* force,
                                                  float dt, int* failed, const MiddleParams& m) {
  constexpr int NA = Layout<NC,Water>::kAtoms;
  float4 x[NA], old[NA], v[NA], high[NA], low[NA];
  ConstraintCluster local = cluster;
  const float4 origin = pos[cluster.atom[0]];
  const float4 originLo = Mixed ? posLo[cluster.atom[0]] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int i = 0; i < NA; ++i) {
    const int atom = cluster.atom[i];
    const float4 p = i == 0 ? origin : pos[atom];
    const float4 lo = Mixed ? (i == 0 ? originLo : posLo[atom]) : make_float4(0.f, 0.f, 0.f, 0.f);
    high[i] = p;
    if constexpr (Middle && Mixed) low[i] = lo;
    if (i == 0) {
      old[i] = make_float4(0.f, 0.f, 0.f, p.w);
    } else {
      old[i] = make_float4((p.x-origin.x)+(lo.x-originLo.x), (p.y-origin.y)+(lo.y-originLo.y),
                           (p.z-origin.z)+(lo.z-originLo.z), p.w);
    }
    v[i] = vel[atom];
    const float4 f = force[atom];
    local.atom[i] = i;
    const float k = (Middle ? 1.f : .5f) * dt * v[i].w;
    v[i].x += k*f.x; v[i].y += k*f.y; v[i].z += k*f.z;
    if constexpr (!Middle)
      x[i] = make_float4(old[i].x+dt*v[i].x, old[i].y+dt*v[i].y, old[i].z+dt*v[i].z, old[i].w);
  }
  if constexpr (Middle) {
    mshake_velocities<NC,Water>(local, old, v, failed);
    const float h = .5f*dt;
    const float noise = (1.f-m.a*m.a)*m.kT;
#pragma unroll
    for (int i = 0; i < NA; ++i) {
      curandStatePhilox4_32_10_t state;
      curand_init(m.seed, (unsigned long long)cluster.atom[i], (*m.step)*4ull, &state);
      const float4 xi = curand_normal4(&state);
      const float4 before = v[i];
      const float sigma = sqrtf(noise*before.w);
      v[i].x = m.a*before.x + sigma*xi.x;
      v[i].y = m.a*before.y + sigma*xi.y;
      v[i].z = m.a*before.z + sigma*xi.z;
      x[i] = make_float4(old[i].x+h*(before.x+v[i].x), old[i].y+h*(before.y+v[i].y),
                          old[i].z+h*(before.z+v[i].z), old[i].w);
    }
  }
  mshake_positions<NC,Water>(local, x, old, v, dt, failed);
#pragma unroll
  for (int i = 0; i < NA; ++i) {
    const int atom = cluster.atom[i];
    const float dx = x[i].x-old[i].x, dy = x[i].y-old[i].y, dz = x[i].z-old[i].z;
    float4 p = high[i];
    if constexpr (Mixed) {
      float4 lo = Middle ? low[i] : __ldca(posLo+atom);
      ff_add3(p, lo, dx, dy, dz);
      posLo[atom] = lo;
    } else {
      p.x += dx; p.y += dy; p.z += dz;
    }
    pos[atom] = p;
    vel[atom] = v[i];
  }
}

template <int NC, bool Mixed>
__device__ __noinline__ void drift_star_nve(const ConstraintCluster& c, float4* pos, float4* posLo,
                                            float4* vel, const float4* force, float dt, int* failed) {
  drift_cluster_fast<NC,false,false,Mixed>(c,pos,posLo,vel,force,dt,failed,MiddleParams{});
}

template <bool Middle, bool Mixed>
__global__ void __launch_bounds__(256)
drift_positions_fast(KindRanges r, const ConstraintCluster* __restrict__ clusters,
                     int freeBase, int nFree, const int* __restrict__ freeAtoms,
                     float4* pos, float4* posLo, float4* vel, const float4* force,
                     float dt, int* failed, unsigned long long* step, int* resetFlag, MiddleParams m) {
  const int t = blockIdx.x*blockDim.x + threadIdx.x;
  if (t == 0) {
    if constexpr (!Middle) ++*step;
    if (resetFlag) *resetFlag = 0;
  }
  if (t >= r.first[5]) {
    if (t >= freeBase && t < freeBase+nFree) {
      const int a = freeAtoms[t-freeBase];
      float4 p = pos[a], v = vel[a];
      const float4 f = force[a];
      float3 d;
      if constexpr (Middle) {
        d = middle_kick_drift(a,v,f,dt,m);
      } else {
        const float k = .5f*dt*v.w;
        v.x += k*f.x; v.y += k*f.y; v.z += k*f.z;
        // Round the NVE drift before adding it, as in the original free-atom path.
        d = make_float3(__fmul_rn(dt,v.x), __fmul_rn(dt,v.y), __fmul_rn(dt,v.z));
      }
      if constexpr (Mixed) {
        float4 lo = posLo[a];
        ff_add3(p, lo, d.x, d.y, d.z);
        posLo[a] = lo;
      } else {
        p.x += d.x; p.y += d.y; p.z += d.z;
      }
      pos[a] = p;
      vel[a] = v;
    }
    return;
  }
  const ConstraintCluster& c = clusters[t];
  switch (kind_of(r,t)) {
    case 0: drift_cluster_fast<3,true,Middle,Mixed>(c,pos,posLo,vel,force,dt,failed,m); break;
    case 1: drift_cluster_fast<1,false,Middle,Mixed>(c,pos,posLo,vel,force,dt,failed,m); break;
    case 2: drift_cluster_fast<2,false,Middle,Mixed>(c,pos,posLo,vel,force,dt,failed,m); break;
    case 3:
      if constexpr (Middle) drift_cluster_fast<3,false,Middle,Mixed>(c,pos,posLo,vel,force,dt,failed,m);
      else drift_star_nve<3,Mixed>(c,pos,posLo,vel,force,dt,failed);
      break;
    default:
      if constexpr (Middle) drift_cluster_fast<4,false,Middle,Mixed>(c,pos,posLo,vel,force,dt,failed,m);
      else drift_star_nve<4,Mixed>(c,pos,posLo,vel,force,dt,failed);
      break;
  }
}

template <bool Middle, bool Mixed>
int drift_block_size() {
  // CUDA devices can differ across simulations hosted by the same thread.
  static thread_local int lastDevice = -1;
  static thread_local int selected = 0;
  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  if (lastDevice == device) return selected;
  auto kernel = drift_positions_fast<Middle,Mixed>;
  int bestThreads = 0;
  for (int block : {64,128,256}) {
    int resident;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,block,0));
    // Keep the smaller CTA when the sizes have equal resident warps.
    if (resident*block > bestThreads) {
      bestThreads = resident*block;
      selected = block;
    }
  }
  if (selected == 0) fail("No supported constrained drift block size");
  lastDevice = device;
  return selected;
}

__global__ void velocities_kernel(KindRanges r, int waterMshake, const ConstraintCluster* __restrict__ clusters,
                                  const float4* __restrict__ pos, float4* vel, int* failed) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= r.first[5]) return;
  const ConstraintCluster& c = clusters[t];
  switch (kind_of(r, t)) {
    case 0:
      if (waterMshake > 0) mshake_velocities<3, true>(c, pos, vel, failed);
      else settle_velocities(c, pos, vel, failed);
      break;
    case 1: mshake_velocities<1, false>(c, pos, vel, failed); break;
    case 2: mshake_velocities<2, false>(c, pos, vel, failed); break;
    case 3: mshake_velocities<3, false>(c, pos, vel, failed); break;
    default: mshake_velocities<4, false>(c, pos, vel, failed); break;
  }
}

}  // namespace

ConstraintSetup setup_constraints_explicit(const Topology& top, const std::vector<std::array<double, 3>>& constraints) {
  ConstraintSetup cs;
  cs.bondConstrained.assign(top.bonds.size(), 0);
  cs.angleRigid.assign(top.angles.size(), 0);
  const int n = top.natoms;
  std::map<std::pair<int, int>, double> dist;
  std::vector<std::vector<int>> nb(n);
  for (const auto& c : constraints) {
    const int i = (int)c[0], j = (int)c[1];
    if (i < 0 || j < 0 || i >= n || j >= n || i == j) fail("constraint %d-%d out of range", i, j);
    dist[std::minmax(i, j)] = c[2];
    nb[i].push_back(j);
    nb[j].push_back(i);
  }
  auto has = [&](int a, int b) { return dist.count(std::minmax(a, b)) > 0; };
  std::vector<char> used(n, 0);
  // rigid waters: an atom with exactly two constrained partners that are constrained to each other
  for (int o = 0; o < n; ++o) {
    if (used[o] || nb[o].size() != 2) continue;
    const int h1 = nb[o][0], h2 = nb[o][1];
    if (nb[h1].size() != 2 || nb[h2].size() != 2 || !has(h1, h2)) continue;
    if (top.mass[o] < top.mass[h1] || top.mass[o] < top.mass[h2]) continue;  // the heaviest atom is the centre
    ConstraintCluster cl{};
    cl.atom[0] = o; cl.atom[1] = h1; cl.atom[2] = h2; cl.atom[3] = cl.atom[4] = -1;
    cl.nAtoms = 3; cl.nCons = 3; cl.isWater = 1;
    const double d01 = dist[std::minmax(o, h1)], d02 = dist[std::minmax(o, h2)];
    if (std::fabs(d01 - d02) > 1e-6) fail("rigid water %d with unequal O-H constraints", o);
    cl.a[0] = 0; cl.b[0] = 1; cl.d2[0] = (float)(d01 * d01);
    cl.a[1] = 0; cl.b[1] = 2; cl.d2[1] = (float)(d02 * d02);
    const double dhh = dist[std::minmax(h1, h2)];
    cl.a[2] = 1; cl.b[2] = 2; cl.d2[2] = (float)(dhh * dhh);
    cs.clusters.push_back(cl);
    cs.nConstraints += 3;
    ++cs.nWaters;
    used[o] = used[h1] = used[h2] = 1;
  }
  // stars: the centre is the atom with more constrained partners (ties: the heavier atom)
  std::set<std::pair<int, int>> done;
  std::vector<int> order(n);
  for (int a = 0; a < n; ++a) order[a] = a;
  std::sort(order.begin(), order.end(), [&](int x, int y) {
    return nb[x].size() != nb[y].size() ? nb[x].size() > nb[y].size() : top.mass[x] > top.mass[y];
  });
  for (int c : order) {
    if (used[c]) continue;
    std::vector<int> leaves;
    for (int l : nb[c])
      if (!used[l] && !done.count(std::minmax(c, l))) leaves.push_back(l);
    if (leaves.empty()) continue;
    if (leaves.size() > 4) fail("atom %d has %zu constraints; at most 4 per group are supported", c, leaves.size());
    ConstraintCluster cl{};
    for (int& a : cl.atom) a = -1;
    cl.atom[0] = c;
    cl.nAtoms = 1;
    for (int l : leaves) {
      if (nb[l].size() != 1) fail("constraint network at atom %d is not a star (atom %d has other constraints)", c, l);
      cl.atom[cl.nAtoms] = l;
      cl.a[cl.nCons] = 0;
      cl.b[cl.nCons] = (unsigned char)cl.nAtoms;
      const double dl = dist[std::minmax(c, l)];
      cl.d2[cl.nCons] = (float)(dl * dl);
      ++cl.nAtoms;
      ++cl.nCons;
      done.insert(std::minmax(c, l));
      used[l] = 1;
    }
    used[c] = 1;
    cs.clusters.push_back(cl);
    cs.nConstraints += cl.nCons;
  }
  // bonded terms made redundant (as ACEMD 4 removes constrained bonds; the angles of rigid waters)
  for (size_t b = 0; b < top.bonds.size(); ++b)
    if (has(top.bonds[b].i, top.bonds[b].j)) cs.bondConstrained[b] = 1;
  for (size_t k = 0; k < top.angles.size(); ++k) {
    const auto& an = top.angles[k];
    if (has(an.i, an.j) && has(an.j, an.k) && has(an.i, an.k)) cs.angleRigid[k] = 1;
  }
  log_printf("# Constraints (from the system): %d rigid waters, %zu groups, %d constraints\n", cs.nWaters,
              cs.clusters.size(), cs.nConstraints);
  if ((size_t)cs.nConstraints != dist.size()) fail("internal: %d of %zu constraints placed", cs.nConstraints, dist.size());
  return cs;
}

Constraints::Constraints(const std::vector<ConstraintCluster>& clusters, double dtAkma, int natoms)
    : n_((int)clusters.size()), dt_((float)dtAkma), failed_(1) {
  // Group by kind: water, then hydrogen groups with 1..4 constraints
  std::vector<ConstraintCluster> sorted;
  for (int kind = 0; kind < 5; ++kind) {
    first_[kind] = (int)sorted.size();
    for (auto& c : clusters)
      if ((kind == 0) ? c.isWater : (!c.isWater && c.nCons == kind)) sorted.push_back(c);
  }
  first_[5] = (int)sorted.size();
  clusters_.upload(sorted);
  std::vector<unsigned char> covered(natoms,0);
  for(const auto& c:clusters) for(int i=0;i<c.nAtoms;++i) covered[c.atom[i]]=1;
  std::vector<int> freeAtoms;
  for(int a=0;a<natoms;++a) if(!covered[a]) freeAtoms.push_back(a);
  freeAtoms_.upload(freeAtoms);
  failed_.zero();
  // Rigid waters use M-SHAKE (tolerance 1e-6): the single-precision analytic SETTLE lost energy steadily in NVE
  // (DHFR, 1 fs: -440 kcal/mol/ns with SETTLE, +44 with M-SHAKE, at 0.4% of the step time). ACEMD_WATER_SETTLE=1 restores SETTLE.
  {
    const char* ws = std::getenv("ACEMD_WATER_SETTLE");  // unset: M-SHAKE; 2: double-precision SETTLE; else SETTLE
    waterMshake_ = !ws ? 1 : (std::string(ws) == "2" ? -1 : 0);
  }
  {  // set every time: a process may run several simulations (Python API)
    const char* x = std::getenv("ACEMD_SHAKE_EXTRA");
    const int e = x ? std::atoi(x) : 1;
    CUDA_CHECK(cudaMemcpyToSymbol(cExtraIter, &e, sizeof(int)));
  }
  log_printf("# Constraints: %s for %d waters, M-SHAKE for %d hydrogen groups\n", waterMshake_ > 0 ? "M-SHAKE" : waterMshake_ < 0 ? "SETTLE (double)" : "SETTLE",
              first_[1] - first_[0], first_[5] - first_[1]);
}

void Constraints::positions(float4* pos, const float4* oldPos, float4* vel, cudaStream_t s) {
  if (!n_) return;
  KindRanges r;
  for (int k = 0; k < 6; ++k) r.first[k] = first_[k];
  positions_kernel<<<blocks_for(n_, kThreads), kThreads, 0, s>>>(r, waterMshake_, clusters_.data(), pos, oldPos, vel,
                                                                 dt_, failed_.data());
  CUDA_CHECK_LAUNCH();
}

void Constraints::kick_drift(float4* pos, float4* posLo, float4* vel, const float4* force,
                              unsigned long long* step, cudaStream_t s, int* resetFlag, const MiddleParams& m) {
  KindRanges r;
  for(int k=0;k<6;++k) r.first[k]=first_[k];
  const int fb=(n_+31)&~31;
  const int nf=(int)freeAtoms_.size();
  const char* blockOverride = std::getenv("ACEMD_FUSED_BLOCK");
  if (!blockOverride && waterMshake_ == 1 && (posLo || !m.on)) {
    auto launch = [&](auto middle, auto mixed) {
      constexpr bool Middle = decltype(middle)::value, Mixed = decltype(mixed)::value;
      const int block = drift_block_size<Middle,Mixed>();
      drift_positions_fast<Middle,Mixed><<<blocks_for(fb+nf,block),block,0,s>>>(
          r,clusters_.data(),fb,nf,freeAtoms_.data(),pos,posLo,vel,force,dt_,failed_.data(),step,resetFlag,m);
    };
    if (m.on) launch(std::true_type{}, std::true_type{});
    else if (posLo) launch(std::false_type{}, std::true_type{});
    else launch(std::false_type{}, std::false_type{});
    CUDA_CHECK_LAUNCH();
    return;
  }
  const int block = blockOverride ? std::atoi(blockOverride) : 64;
  drift_positions_kernel<<<blocks_for(fb+nf,block),block,0,s>>>(r,waterMshake_,clusters_.data(),fb,nf,
    freeAtoms_.data(),pos,posLo,vel,force,dt_,failed_.data(),step,resetFlag,m);
  CUDA_CHECK_LAUNCH();
}

void Constraints::velocities(const float4* pos, float4* vel, cudaStream_t s) {
  if (!n_) return;
  KindRanges r;
  for (int k = 0; k < 6; ++k) r.first[k] = first_[k];
  velocities_kernel<<<blocks_for(n_, kThreads), kThreads, 0, s>>>(r, waterMshake_, clusters_.data(), pos, vel,
                                                                  failed_.data());
  CUDA_CHECK_LAUNCH();
}

int Constraints::failures(cudaStream_t s) {
  int f = 0;
  CUDA_CHECK(cudaMemcpyAsync(&f, failed_.data(), sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (f) failed_.zero(s);
  return f;
}

}  // namespace acemd
