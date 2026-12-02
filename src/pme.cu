#define SPREAD_BRICK 2
#define SPREAD_BLOCK 256
#define SPREAD_CHUNK 256
#define FORCE_BLOCK 256
#include "pme.hpp"
#include "fft_packed.cuh"
#include "fft_bcc.cuh"
#include "fft_bcc_simt.cuh"

#include <cstdlib>
#include <algorithm>

#include <cmath>
#include <limits>

#include "topology.hpp"

namespace acemd {
namespace {

#define CUFFT_CHECK(call)                                                                          \
  do {                                                                                             \
    cufftResult r_ = (call);                                                                       \
    if (r_ != CUFFT_SUCCESS) ::acemd::fail("cuFFT error %d at %s:%d", (int)r_, __FILE__, __LINE__); \
  } while (0)

constexpr int kOrder = 4;
constexpr int kMaxK3 = 256;  // PME_LIST_LEN

// Order-4 B-spline weights M_0..M_3 of fractional offset x (pme/spline_4.cuh); point base-3+j
__device__ __forceinline__ float4 spline(float x) {
  float x2 = x * x, x3 = x2 * x;
  return make_float4((1.0f + 3.0f * (x2 - x) - x3) * (1.0f / 6.0f), x3 * 0.5f - x2 + (2.0f / 3.0f),
                     (-x3 + x2 + x) * 0.5f + (1.0f / 6.0f), x3 * (1.0f / 6.0f));
}
__device__ __forceinline__ float4 dspline(float x) {
  float x2 = x * x;
  return make_float4(-0.5f * (1.0f - x) * (1.0f - x), 1.5f * x2 - 2.0f * x, -1.5f * x2 + x + 0.5f, 0.5f * x2);
}
__device__ __forceinline__ float comp(float4 v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
// One B-spline weight M_j(x) (same polynomials as spline())
__device__ __forceinline__ float spline1(float x, int j) {
  float x2 = x * x, x3 = x2 * x;
  return j == 0 ? (1.0f + 3.0f * (x2 - x) - x3) * (1.0f / 6.0f)
       : j == 1 ? x3 * 0.5f - x2 + (2.0f / 3.0f)
       : j == 2 ? (-x3 + x2 + x) * 0.5f + (1.0f / 6.0f)
                : x3 * (1.0f / 6.0f);
}

// 1+2. scale_coordinates_kernel + pme_fill_charges_grid_kernel: grid coordinates (origin at the
// box centre, as NAMD's lattice), then each atom claims its grid cell; losers go to the overflow list.
// Atoms are taken in cell order (slot k of the nonbonded cell arrays), so that neighbouring grid
// cells refer to neighbouring scaled_ entries; the occupancy grid stores slot + 1.
__device__ __forceinline__ bool slot_used(const CellView& cv, int k) {
  return k < cv.nSlots && (k & (cv.cap - 1)) < cv.count[k / cv.cap];
}

__global__ void scale_occupy_kernel(CellView cv, float3 origin, Box box, int3 K, float4* out, int* occ, int* overflow,
                                    int* overflowLen) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!slot_used(cv, i)) return;
  float4 p = cv.pos[i];
  float sx = (p.x - origin.x) * box.invL.x, sy = (p.y - origin.y) * box.invL.y, sz = (p.z - origin.z) * box.invL.z;
  float ux = K.x * (sx - floorf(sx)), uy = K.y * (sy - floorf(sy)), uz = K.z * (sz - floorf(sz));
  if (ux >= K.x) ux = 0.0f;
  if (uy >= K.y) uy = 0.0f;
  if (uz >= K.z) uz = 0.0f;
  out[i] = make_float4(ux, uy, uz, p.w);
  int cell = ((int)ux * K.y + (int)uy) * K.z + (int)uz;
  if (atomicCAS(occ + cell, 0, i + 1) != 0) overflow[atomicAdd(overflowLen, 1)] = i;
}

__device__ __forceinline__ int occupancy_cell(float4 p, int3 K) { return ((int)p.x * K.y + (int)p.y) * K.z + (int)p.z; }

// Reset the occupancy grid and overflow list for the next evaluation (energy-only calls).
__global__ void reset_occupancy_kernel(CellView cv, const float4* __restrict__ u, int3 K, int* occ, int* overflowLen) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) *overflowLen = 0;
  if (slot_used(cv, i)) occ[occupancy_cell(u[i], K)] = 0;
}

// 3a. pme_fill_charges_accumulate: block (K3, 4) covers grid points (x, y..y+3, all z).
// (A shared-memory tiled version and an atomic scatter were both measured slower: the repeated
// occupancy/atom reads hit in L1, and the scatter's atomics contend with the pair kernel.)
// Each thread first sums, over the 16 (dx,dy) cells at its z, the z-spline vectors of their
// atoms weighted by q * Mx * My; the four z-neighbours are then combined through shared memory.
__global__ void accumulate_kernel(int3 K, int dim3, const int* __restrict__ occ, const float4* __restrict__ u,
                                  float* qarr) {
  extern __shared__ float4 shM[];
  const int x = blockIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = threadIdx.x;
  const bool valid = y < K.y;
  float4 M = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (valid) {
#pragma unroll
    for (int dx = 0; dx < kOrder; ++dx) {
      int cx = x + dx; if (cx >= K.x) cx -= K.x;
#pragma unroll
      for (int dy = 0; dy < kOrder; ++dy) {
        int cy = y + dy; if (cy >= K.y) cy -= K.y;
        int a = occ[(cx * K.y + cy) * K.z + z];
        if (!a) continue;
        float4 p = u[a - 1];
        float fx = p.x - (int)p.x, fy = p.y - (int)p.y, fz = p.z - (int)p.z;
        float w = p.w * spline1(fx, kOrder - 1 - dx) * spline1(fy, kOrder - 1 - dy);
        float4 mz = spline(fz);
        M.x += w * mz.x; M.y += w * mz.y; M.z += w * mz.z; M.w += w * mz.w;
      }
    }
  }
  float4* row = shM + threadIdx.y * blockDim.x;
  row[z] = M;
  __syncthreads();
  if (valid) {
    int K3 = blockDim.x;
    float val = row[z].w + row[(z + 1) % K3].z + row[(z + 2) % K3].y + row[(z + 3) % K3].x;
    qarr[((size_t)x * K.y + y) * dim3 + z] = val;
  }
}

// 3b. pme_fill_charges_overflow: 64 threads per atom, one per stencil point
__global__ void overflow_kernel(const int* __restrict__ list, const int* __restrict__ len, const float4* __restrict__ u,
                                int3 K, int dim3, float* qarr) {
  int count = *len;
  for (int idx = blockIdx.x * blockDim.y + threadIdx.y; idx < count; idx += gridDim.x * blockDim.y) {
    float4 p = u[list[idx]];
    int t = threadIdx.x, l = t & 3, k = (t >> 2) & 3, j = (t >> 4) & 3;
    int ix = (int)p.x - kOrder + 1 + j; if (ix < 0) ix += K.x;
    int iy = (int)p.y - kOrder + 1 + k; if (iy < 0) iy += K.y;
    int iz = (int)p.z - kOrder + 1 + l; if (iz < 0) iz += K.z;
    float v = comp(spline(p.x - (int)p.x), j) * p.w * comp(spline(p.y - (int)p.y), k) * comp(spline(p.z - (int)p.z), l);
    atomicAdd(qarr + ((size_t)ix * K.y + iy) * dim3 + iz, v);
  }
}

// ESP mesh kernel psi_0^cs(y) / psi_0^cs(0), y in [0, 1], as a Chebyshev series in y^2
constexpr int kEspPsi = 17;
__constant__ float cEspPsi[kEspPsi];

__device__ __forceinline__ float esp_psi(float y2) {
  const float u = 2.0f * y2 - 1.0f, u2 = 2.0f * u;
  float b1 = 0.0f, b2 = 0.0f;
#pragma unroll
  for (int k = kEspPsi - 1; k >= 1; --k) {
    const float b0 = fmaf(u2, b1, cEspPsi[k] - b2);
    b2 = b1;
    b1 = b0;
  }
  return fmaf(u, b1, cEspPsi[0] - b2);
}

// ---------------------------------------------------------------- ESP prolate mesh window
// phi(t) = winNorm psi_0^cw(2t/P) on |t| <= P/2 grid units; Chebyshev series in y^2, y = 2t/P.
constexpr int kEspWin = 8;
__constant__ float cWin[kEspWin], cDWin[kEspWin - 1];
__constant__ float cWinNorm;

// Power series in u = 2x - 1 (Horner; converted from the Chebyshev fit on the host)
template <int N>
__device__ __forceinline__ float cheb_c(const float* c, float x) {
  const float u = 2.0f * x - 1.0f;
  float s = c[N - 1];
#pragma unroll
  for (int k = N - 2; k >= 0; --k) s = fmaf(s, u, c[k]);
  return s;
}

// Window weights (and d phi/dt) at the P grid points m0 .. m0+P-1 around grid coordinate g.
template <int P, bool D>
__device__ __forceinline__ int esp_weights(float g, float* w, float* dw) {
  const int m0 = (int)ceilf(g - 0.5f * P);
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const float y = (2.0f / P) * ((float)(m0 + j) - g), x = fminf(y * y, 1.0f);
    w[j] = cWinNorm * cheb_c<kEspWin>(cWin, x);
    if (D) dw[j] = cWinNorm * (4.0f / P) * y * cheb_c<kEspWin - 1>(cDWin, x);
  }
  // Normalise to a partition of unity (sum of weights = 1 for every position): each atom then
  // deposits exactly its charge, so the window's small ripple cannot leak a net charge into the
  // k != 0 modes (seen as large force errors on a non-neutral system). Derivative to match.
  float sw = 0.0f, sd = 0.0f;
#pragma unroll
  for (int j = 0; j < P; ++j) { sw += w[j]; if (D) sd += dw[j]; }
  const float inv = 1.0f / sw;
#pragma unroll
  for (int j = 0; j < P; ++j) {
    w[j] *= inv;
    if (D) dw[j] = (dw[j] - w[j] * sd) * inv;
  }
  return m0;
}

// Exact charge and dipole moments on the conventional cubic coset, C1 when
// entering/leaving the stencil. Unlike the normalized prolate window this
// requires evaluating only one small polynomial pair per coordinate. Return
// the negative derivative with respect to g: the gather already uses +q.
__constant__ float cSI[5];
template<int P,bool D>
__device__ __forceinline__ int si_weights(float g,float* w,float* dw) {
  const int m0=__float2int_ru(g-0.5f*P);
  const float t=g-float(m0+1);
  if constexpr(P==3){
    const float r=t*t,c=r-.25f,h=c*c,p=fmaf(r,fmaf(r,cSI[2],cSI[1]),cSI[0]);
    const float v=fmaf(h,p,.25f+r);
    w[0]=.5f*(v-t);w[1]=1.f-v;w[2]=.5f*(v+t);
    if constexpr(D){
      const float dp=fmaf(2.f*r,cSI[2],cSI[1]);
      const float vp=2.f*t*fmaf(h,dp,fmaf(2.f*c,p,1.f));
      dw[0]=.5f*(1.f-vp);dw[1]=vp;dw[2]=-.5f*(vp+1.f);
    }
  } else {
    static_assert(P==4);
    const float x=2.f*t-1.f,r=x*x,c=1.f-r,h=c*c,v=cSI[0];
    const float ga=fmaf(r,cSI[3],cSI[1]),et=fmaf(r,cSI[4],cSI[2]);
    const float sr=fmaf(h,ga,.5f*fmaf(t,t-1.f,v));
    const float b=.25f*v-.125f,a=.125f-.75f*v;
    const float tp=fmaf(h,et,fmaf(b,r,a)),tr=x*tp;
    const float am=.5f*(sr+tr),dp=.5f*(sr-tr);
    w[0]=am;w[1]=1.f-t-2.f*am+dp;w[2]=t+am-2.f*dp;w[3]=dp;
    if constexpr(D){
      const float hr=-2.f*c,rt=4.f*x;
      const float ds=fmaf(rt,fmaf(hr,ga,h*cSI[3]),t-.5f);
      const float dt=fmaf(x*rt,b+fmaf(hr,et,h*cSI[4]),2.f*tp);
      const float aa=.5f*(ds+dt),dd=.5f*(ds-dt);
      dw[0]=-aa;dw[1]=1.f+2.f*aa-dd;dw[2]=-1.f-aa+2.f*dd;dw[3]=-dd;
    }
  }
  return m0;
}

__device__ __forceinline__ int wrap_index(int m, int k) {
  m %= k;
  return m < 0 ? m + k : m;
}

__device__ __forceinline__ int wrap_one_image(int m, int k) {
  return m < 0 ? m + k : (m >= k ? m - k : m);
}

// One block per brick of BR^3 cells: the brick's atoms are spread into a shared-memory tile
// (P^3 points each) accumulated as 32-bit fixed point (native shared integer atomics; float ones
// are compare-and-swap loops), then the tile is added to the global grid (global float atomics,
// nonzero points). Atoms are taken one cell at a time (<= 64), weights computed in parallel.
constexpr int kSpreadChunk = SPREAD_CHUNK;
constexpr float kGridFix = 262144.0f, kInvGridFix = 1.0f / 262144.0f;  // 2^18
#include "prolate_spread.cuh"
#ifndef SPREAD_CONST_GRID
#define SPREAD_CONST_GRID 1
#endif
#ifndef SPREAD_PREFIX
#define SPREAD_PREFIX 0
#endif

template <int P, int TILE=0, int GRID=0, int BAT=0, bool SI=false, bool PROLATE=false>
__global__ void __launch_bounds__(PROLATE ? 128 : SPREAD_BLOCK) esp_spread_kernel(CellView cv, int unusedBR, float3 gs, int3 gridShape, int Targ, int zStride, float3 margin,
                                                         float* grid, float offset = 0.0f) {
  constexpr int BR=SPREAD_BRICK;
  const int3 K = GRID ? make_int3(GRID, GRID, GRID) : gridShape;
  const int dim3 = GRID ? 2 * (GRID / 2 + 1) : zStride;
  const int T=TILE?TILE:Targ;
  const int stride = PROLATE ? T + (T % 2 == 0) : T;
  constexpr int chunk = PROLATE ? 128 : kSpreadChunk;
  const int brick= BAT==2 ? (int)blockIdx.x>>1 : (int)blockIdx.x;
  if constexpr(BAT) {
    const int cos=BAT==2 ? blockIdx.x&1 : blockIdx.y;
    offset=0.5f*cos;
    grid+=cos*K.x*K.y*dim3;
  }
  extern __shared__ int itile[];
  __shared__ float wts[chunk][3][P];
  __shared__ int m0s[chunk][3];
  const int tid = threadIdx.x, nt = PROLATE ? 128 : SPREAD_BLOCK;
  const int nb[3] = {(cv.nc.x + BR - 1) / BR, (cv.nc.y + BR - 1) / BR, (cv.nc.z + BR - 1) / BR};
  const int br[3] = {brick % nb[0], (brick / nb[0]) % nb[1], brick / (nb[0] * nb[1])};
  for (int k = tid; k < T * T * stride; k += nt) itile[k] = 0;
  const int Kd[3] = {K.x, K.y, K.z}, ncd[3] = {cv.nc.x, cv.nc.y, cv.nc.z};
  int O[3];
#pragma unroll
  for (int d = 0; d < 3; ++d) O[d] = (int)ceilf((float)(br[d] * BR) * Kd[d] / ncd[d] - 0.5f * P - offset - (d==0?margin.x:d==1?margin.y:margin.z));
  // Atoms of the whole brick at once (in chunks of kSpreadChunk): per-cell counts and prefix.
  __shared__ int cstart[28], ccell[27];
  constexpr int nsub = BR * BR * BR;  // <= 27
  if constexpr (PROLATE || SPREAD_PREFIX) {
    if (tid < nsub) {
      const int c[3] = {br[0] * BR + tid % BR, br[1] * BR + (tid / BR) % BR, br[2] * BR + tid / (BR * BR)};
      int cnt = 0, cell = 0;
      if (c[0] < ncd[0] && c[1] < ncd[1] && c[2] < ncd[2]) {
        cell = c[0] + ncd[0] * (c[1] + ncd[1] * c[2]);
        cnt = min(cv.count[cell], cv.cap);
      }
      int sum = cnt;
#pragma unroll
      for (int delta = 1; delta < nsub; delta *= 2) {
        const int prev = __shfl_up_sync((1u << nsub) - 1, sum, delta);
        if (tid >= delta) sum += prev;
      }
      cstart[tid] = sum - cnt;
      ccell[tid] = cell;
      if (tid == nsub - 1) cstart[nsub] = sum;
    }
  } else if (tid == 0) {
    int acc = 0;
    for (int sub = 0; sub < nsub; ++sub) {
      const int c[3] = {br[0] * BR + sub % BR, br[1] * BR + (sub / BR) % BR, br[2] * BR + sub / (BR * BR)};
      int cnt = 0, cell = 0;
      if (c[0] < ncd[0] && c[1] < ncd[1] && c[2] < ncd[2]) {
        cell = c[0] + ncd[0] * (c[1] + ncd[1] * c[2]);
        cnt = min(cv.count[cell], cv.cap);
      }
      cstart[sub] = acc; ccell[sub] = cell; acc += cnt;
    }
    cstart[nsub] = acc;
  }
  __syncthreads();
  const int total = cstart[nsub];
  for (int base = 0; base < total; base += chunk) {
    const int n = min(chunk, total - base);
    if (base > 0) __syncthreads();  // previous chunk consumed
    for (int w = tid; w < n * 3; w += nt) {  // one thread per (atom, dimension): P weights, normalised
      const int at = w / 3, d = w - 3 * at, ga = base + at;
      int sub = 0;
      while (cstart[sub + 1] <= ga) ++sub;
      const float4 p = cv.pos[ccell[sub] * cv.cap + (ga - cstart[sub])];
      const float g = (d == 0 ? p.x * gs.x : d == 1 ? p.y * gs.y : p.z * gs.z)-offset;
      int m0;
      float wv[P],inv;
      if constexpr(SI){
        m0=si_weights<P,false>(g,wv,nullptr);
        inv=d==0?p.w*kGridFix:1.f;
      } else {
        m0=(int)ceilf(g-0.5f*P);
        float sw=0.f;
#pragma unroll
        for(int j=0;j<P;++j){
          const float y=(2.f/P)*((float)(m0+j)-g);
          wv[j]=cheb_c<kEspWin>(cWin,fminf(y*y,1.f));sw+=wv[j];
        }
        inv=(d==0?p.w*kGridFix:1.f)/sw;
      }
#pragma unroll
      for(int j=0;j<P;++j)wts[at][d][j]=wv[j]*inv;
      m0s[at][d] = m0 - O[d];
    }
    __syncthreads();
    for (int w = tid; w < n * P; w += nt) {  // one thread per (atom, x): a y-z plane
      const int a = w / P, ix = w - a * P;
      const float vx = wts[a][0][ix];
      float wz[P];
#pragma unroll
      for (int iz = 0; iz < P; ++iz) wz[iz] = wts[a][2][iz];
#pragma unroll
      for (int iy = 0; iy < P; ++iy) {
        const float vxy = vx * wts[a][1][iy];
        int* col = &itile[((m0s[a][0] + ix) * T + (m0s[a][1] + iy)) * stride + m0s[a][2]];
#pragma unroll
        for (int iz = 0; iz < P; ++iz) atomicAdd(col + iz, __float2int_rn(vxy * wz[iz]));
      }
    }
  }
  __syncthreads();
  for (int k = tid; k < T * T * T; k += nt) {
    int iv;
    if constexpr (!PROLATE) {
      iv = itile[k];
      if (iv == 0) continue;
    }
    const int ix = k / (T * T), iy = (k / T) % T, iz = k % T;
    if constexpr (PROLATE) {
      iv = itile[(ix * T + iy) * stride + iz];
      if (iv == 0) continue;
    }
    constexpr bool pow2 = GRID > 0 && (GRID & (GRID - 1)) == 0;
    const int gx = pow2 ? (O[0] + ix) & (GRID - 1) :
                   PROLATE ? wrap_one_image(O[0] + ix, K.x) : wrap_index(O[0] + ix, K.x);
    const int gy = pow2 ? (O[1] + iy) & (GRID - 1) :
                   PROLATE ? wrap_one_image(O[1] + iy, K.y) : wrap_index(O[1] + iy, K.y);
    const int gz = pow2 ? (O[2] + iz) & (GRID - 1) :
                   PROLATE ? wrap_one_image(O[2] + iz, K.z) : wrap_index(O[2] + iz, K.z);
    atomicAdd(&grid[((size_t)gx * K.y + gy) * dim3 + gz], iv * kInvGridFix);
  }
}

#include "bcc_spread_tuned.cuh"

// One thread per atom: interpolate the force from the convolved grid.
template <int P, bool POW2 = false>
__global__ void esp_force_kernel(CellView cv, float3 gs, int3 K, int dim3, const float* __restrict__ grid,
                                 float factor, float3* force, int forceN) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cv.nSlots || (i & (cv.cap - 1)) >= cv.count[i / cv.cap]) return;
  const float4 p = cv.pos[i];
  float wx[P], wy[P], wz[P], dx[P], dy[P], dz[P];
  const int mx = esp_weights<P, true>(p.x * gs.x, wx, dx);
  const int my = esp_weights<P, true>(p.y * gs.y, wy, dy);
  const int mz = esp_weights<P, true>(p.z * gs.z, wz, dz);
  float3 f = make_float3(0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int ix = 0; ix < P; ++ix) {
    const int gx = (POW2 ? ((mx + ix) & (K.x - 1)) : wrap_index(mx + ix, K.x));
#pragma unroll
    for (int iy = 0; iy < P; ++iy) {
      const float* row = grid + ((size_t)gx * K.y + (POW2 ? ((my + iy) & (K.y - 1)) : wrap_index(my + iy, K.y))) * dim3;
      float t = 0.0f, tz = 0.0f;
#pragma unroll
      for (int iz = 0; iz < P; ++iz) {
        const float v = row[(POW2 ? ((mz + iz) & (K.z - 1)) : wrap_index(mz + iz, K.z))];
        t += wz[iz] * v;
        tz += dz[iz] * v;
      }
      f.x += dx[ix] * wy[iy] * t;
      f.y += wx[ix] * dy[iy] * t;
      f.z += wx[ix] * wy[iy] * tz;
    }
  }
  const float s = factor * p.w;
  soa_store(force,forceN,cv.atom[i],make_float3(s * f.x * gs.x, s * f.y * gs.y, s * f.z * gs.z));
}

// Densely assign all atoms of a spatially contiguous 2^3-cell brick.
template<int P, bool POW2=false, int BLOCK=128, bool CACHED_P4=false, int COS=0, int PROLATE_TILE=0>
__global__ void __launch_bounds__(BLOCK, 512/BLOCK) esp_force_brick_kernel(CellView cv, float3 gs, int3 K, int dim3,
                                           const float* grid, float factor, float3* force, int forceN,
                                           float3 margin={}) {
  __shared__ int cstart[9], ccell[8];
  const int tid=threadIdx.x;
  const int nbx=(cv.nc.x+1)/2, nby=(cv.nc.y+1)/2;
  const int bx=blockIdx.x%nbx, by=(blockIdx.x/nbx)%nby, bz=blockIdx.x/(nbx*nby);
  if(tid<8) {
    const int x=bx*2+(tid&1), y=by*2+((tid>>1)&1), z=bz*2+(tid>>2);
    int cnt=0,cell=0;
    if(x<cv.nc.x && y<cv.nc.y && z<cv.nc.z) {
      cell=x+cv.nc.x*(y+cv.nc.y*z);cnt=min(cv.count[cell],cv.cap);
    }
    ccell[tid]=cell;
    int sum=cnt;
#pragma unroll
    for(int d=1;d<8;d*=2) {int v=__shfl_up_sync(0xff,sum,d,8); if(tid>=d)sum+=v;}
    cstart[tid]=sum-cnt;
    if(tid==7)cstart[8]=sum;
  }
  // Pack the bounded brick into one small padded tile when the host's bound fits.
  // A pitch of 11 eliminates the even row-stride pattern of a 10-wide tile.
  constexpr bool CACHE = CACHED_P4 || PROLATE_TILE;
  constexpr int T = PROLATE_TILE ? PROLATE_TILE : 10;
  constexpr int PITCH = T + (T % 2 == 0);
  static_assert(!CACHED_P4 || (P==4 && POW2));
  extern __shared__ float tile[];
  int ox,oy,oz;
  constexpr float offset = COS == 2 ? 0.5f : 0.0f;
  if constexpr (CACHED_P4) {
    ox=__float2int_ru((float)(bx*2)*32/cv.nc.x-2.0f-offset-margin.x);
    oy=__float2int_ru((float)(by*2)*32/cv.nc.y-2.0f-offset-margin.y);
    oz=__float2int_ru((float)(bz*2)*32/cv.nc.z-2.0f-offset-margin.z);
    for (int k=tid;k<T*T*T;k+=BLOCK) {
      const int x=k/(T*T), y=(k/T)%T, z=k%T;
      tile[(x*T+y)*PITCH+z]=grid[(((ox+x)&31)*32+((oy+y)&31))*34+((oz+z)&31)];
    }
  } else if constexpr (PROLATE_TILE) {
    ox = __float2int_ru((float)(bx * 2) * K.x / cv.nc.x - 0.5f * P - margin.x);
    oy = __float2int_ru((float)(by * 2) * K.y / cv.nc.y - 0.5f * P - margin.y);
    oz = __float2int_ru((float)(bz * 2) * K.z / cv.nc.z - 0.5f * P - margin.z);
    for (int k = tid; k < T * T * T; k += BLOCK) {
      const int x = k / (T * T), y = (k / T) % T, z = k % T;
      const int gx = wrap_one_image(ox + x, K.x);
      const int gy = wrap_one_image(oy + y, K.y);
      const int gz = wrap_one_image(oz + z, K.z);
      tile[(x * T + y) * PITCH + z] = grid[((size_t)gx * K.y + gy) * dim3 + gz];
    }
  }
  __syncthreads();
  for(int rank=tid;rank<cstart[8];rank+=BLOCK) {
    int sub=0;
#pragma unroll
    for(int k=1;k<8;k++)sub+=rank>=cstart[k];
    const int i=ccell[sub]*cv.cap+rank-cstart[sub];
  const float4 p = cv.pos[i];
  float wx[P], wy[P], wz[P], dx[P], dy[P], dz[P];
  const int mx = esp_weights<P, true>(p.x * gs.x - offset, wx, dx);
  const int my = esp_weights<P, true>(p.y * gs.y - offset, wy, dy);
  const int mz = esp_weights<P, true>(p.z * gs.z - offset, wz, dz);
  float3 f = make_float3(0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int ix = 0; ix < P; ++ix) {
    const int gx = CACHE ? mx+ix-ox : (POW2 ? ((mx + ix) & (K.x - 1)) : wrap_index(mx + ix, K.x));
    float tx=0,ty=0,tzz=0;
#pragma unroll
    for (int iy = 0; iy < P; ++iy) {
      const int gy=CACHE ? my+iy-oy : (POW2 ? ((my+iy)&(K.y-1)) : wrap_index(my+iy,K.y));
      float t=0,tz=0;
      const float* row = CACHE ? tile+(gx*T+gy)*PITCH : grid+((size_t)gx*K.y+gy)*dim3;
#pragma unroll
      for (int iz = 0; iz < P; ++iz) {
        const int gz = CACHE ? mz+iz-oz : (POW2 ? ((mz+iz)&(K.z-1)) : wrap_index(mz+iz,K.z));
        const float v = row[gz];
        t += wz[iz]*v;
        tz += dz[iz]*v;
      }
      if constexpr (CACHED_P4) {
        tx+=wy[iy]*t; ty+=dy[iy]*t; tzz+=wy[iy]*tz;
      } else {
        f.x+=dx[ix]*wy[iy]*t; f.y+=wx[ix]*dy[iy]*t; f.z+=wx[ix]*wy[iy]*tz;
      }
    }
    if constexpr (CACHED_P4) { f.x+=dx[ix]*tx; f.y+=wx[ix]*ty; f.z+=wx[ix]*tzz; }
  }
  const float s = factor * p.w;
  float3 v=make_float3(s*f.x*gs.x,s*f.y*gs.y,s*f.z*gs.z);
  if constexpr (COS == 2) { const float3 u=soa_load(force,forceN,cv.atom[i]); v.x+=u.x;v.y+=u.y;v.z+=u.z; }
  soa_store(force,forceN,cv.atom[i],v);
  }
}
#include "bcc_assignment.cuh"
#include "bcc_gather_box.cuh"
#include "bcc_gather_box_probe.cuh"

// 5. PmeKSpace_compute_energy_kernel: block (k1, k2), thread k3 <= K3/2
// espYScale > 0: ESP mesh kernel psi_0(|m| 2 pi rc / cs) in place of exp(-pi^2 m^2 / alpha^2)
template <bool E>
__global__ void kspace_kernel(int3 K, int dim3, float iPiVolume, float3 recip, const float* __restrict__ bm,
                              const float* __restrict__ xp, float espYScale, float2* S, double* energy) {
  int k1 = blockIdx.x, k2 = blockIdx.y, k3 = threadIdx.x;
  float e = 0.0f;
  if (k3 <= K.z / 2 && !(k1 == 0 && k2 == 0 && k3 == 0)) {
    const float* bm1 = bm; const float* bm2 = bm + K.x; const float* bm3 = bm + K.x + K.y;
    const float* xp1 = xp; const float* xp2 = xp + K.x / 2 + 1; const float* xp3 = xp2 + K.y / 2 + 1;
    int k1s = k1 <= K.x / 2 ? k1 : k1 - K.x;
    int k2s = k2 <= K.y / 2 ? k2 : k2 - K.y;
    float m1 = k1s * recip.x, m2 = k2s * recip.y, m3 = k3 * recip.z;
    float theta3 = bm1[k1] * bm2[k2] * bm3[k3];
    const float msq = m1 * m1 + m2 * m2 + m3 * m3;
    float g;
    if (espYScale > 0.0f) {
      const float y2 = msq * espYScale * espYScale;
      g = y2 < 1.0f ? esp_psi(y2) : 0.0f;
    } else {
      g = xp1[abs(k1s)] * xp2[abs(k2s)] * xp3[k3];
    }
    float C = iPiVolume * g / msq;
    size_t ind = ((size_t)k1 * K.y + k2) * (dim3 / 2) + k3;
    float2 q = S[ind];
    float theta = theta3 * C;
    S[ind] = make_float2(q.x * theta, q.y * theta);
    if (E) {
      float q2 = 2.0f * (q.x * q.x + q.y * q.y) * theta3;
      if (k3 == 0 || (k3 == K.z / 2 && !(K.z & 1))) q2 *= 0.5f;
      e = 0.5f * q2 * C;
    }
  }
  if (E) warp_add_energy(energy + kERecip, e);
}

// Coset form of diagonal convolution on the BCC lattice. With aligned charges
// q_±=(a ± exp(-ik.s)*b)/2, U=(G_+|q_+|^2+G_-|q_-|^2)/2.
// Output potentials are 2*dU/da*,2*dU/db* in the convention where the gather
// averages the two cosets. R=(G_++G_-)/2, H=exp(-ik.s)*(G_+-G_-)/2.
template<bool E>
__global__ void bcc_mix(int n,int nz,const float4* __restrict__ blend,float2* mesh,double* energy) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  float e=0.f;
  if(i<n) {
    using namespace packedmesh;
    const float4 g=blend[i]; const float2 h=make_float2(g.y,g.z),a=mesh[i],b=mesh[n+i];
    const float2 va=packedmesh::add(packedmesh::scale(a,g.x),mul(h,b)),vb=packedmesh::add(packedmesh::scale(b,g.x),mul(conj(h),a));
    mesh[i]=va; mesh[n+i]=vb;
    if constexpr(E) {
      const int z=i%(1+nz/2);
      e=((z==0 || z==nz/2)?0.25f:0.5f)*(a.x*va.x+a.y*va.y+b.x*vb.x+b.y*vb.y);
    }
  }
  if constexpr(E) warp_add_energy(energy+kERecip,e);
}

// 6. PmeRealSpace_compute_forces_kernel
// Also resets the occupancy grid and overflow list for the next evaluation.
__global__ void force_kernel(CellView cv, const float4* __restrict__ u, int3 K, int dim3, Box box,
                             const float* __restrict__ qarr, float factor, float3* force, int forceN, int* occ, int* overflowLen) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) *overflowLen = 0;
  if (!slot_used(cv, i)) return;
  float4 p = u[i];
  occ[occupancy_cell(p, K)] = 0;
  int u1 = (int)p.x - kOrder + 1, u2 = (int)p.y - kOrder + 1, u3 = (int)p.z - kOrder + 1;
  float fx = p.x - (int)p.x, fy = p.y - (int)p.y, fz = p.z - (int)p.z;
  float4 Mx = spline(fx), dMx = dspline(fx), My = spline(fy), dMy = dspline(fy), Mz = spline(fz), dMz = dspline(fz);
  float3 f = make_float3(0.0f, 0.0f, 0.0f);
  for (int j = 0; j < kOrder; ++j) {
    int ix = u1 + j; if (ix < 0) ix += K.x;
    float mj = comp(Mx, j), dmj = comp(dMx, j);
    for (int k = 0; k < kOrder; ++k) {
      int iy = u2 + k; if (iy < 0) iy += K.y;
      size_t ofs = ((size_t)ix * K.y + iy) * dim3;
      float mk = comp(My, k), dmk = comp(dMy, k);
      float tx = 0.0f, tz = 0.0f;
      for (int l = 0; l < kOrder; ++l) {
        int iz = u3 + l; if (iz < 0) iz += K.z;
        float g = -qarr[ofs + iz];
        tx += comp(Mz, l) * g;
        tz += comp(dMz, l) * g;
      }
      f.x += tx * dmj * mk;
      f.y += tx * mj * dmk;
      f.z += tz * mj * mk;
    }
  }
  float s = factor * p.w;
  soa_store(force,forceN,cv.atom[i],make_float3(s * f.x * K.x * box.invL.x, s * f.y * K.y * box.invL.y, s * f.z * K.z * box.invL.z));
}

// NAMD compute_b_moduli: 1/|DFT of M4(1..3)|^2
std::vector<float> bspline_moduli(int K) {
  const double M[3] = {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0};
  std::vector<float> out(K);
  for (int m = 0; m < K; ++m) {
    double s1 = 0, s2 = 0;
    for (int j = 0; j < 3; ++j) {
      double arg = 2.0 * M_PI * m * j / K;
      s1 += M[j] * std::cos(arg);
      s2 += M[j] * std::sin(arg);
    }
    out[m] = (float)(1.0 / (s1 * s1 + s2 * s2));
  }
  return out;
}

}  // namespace

double ewald_coefficient(double cutoff, double tolerance) {
  double a = 1.0;
  while (std::erfc(a * cutoff) / cutoff >= tolerance) a *= 2.0;
  double lo = 0.0, hi = a;
  for (int i = 0; i < 100; ++i) {
    a = 0.5 * (lo + hi);
    if (std::erfc(a * cutoff) / cutoff >= tolerance) lo = a; else hi = a;
  }
  return a;
}

int pme_grid_size(double length, double spacing) {
  int n = (int)std::ceil(length / spacing);
  for (;; ++n) {
    if (n % 2) continue;
    int m = n;
    for (int f : {2, 3, 5, 7}) while (m % f == 0) m /= f;
    if (m == 1) return n;
  }
}

// Coset blend of the two parity influence functions (see the BCC FFT): used for Coulomb and for dispersion.
static std::vector<float4> bcc_blend(const std::vector<float>& plus, const std::vector<float>& minus, int N) {
  const int h=N/2+1;
    const bool both=!minus.empty();
    std::vector<float4> blend(plus.size());
    for(int x=0;x<N;++x) for(int y=0;y<N;++y) for(int z=0;z<h;++z) {
      const int i=(x*N+y)*h+z;
      const int kx=x<=N/2?x:x-N,ky=y<=N/2?y:y-N;
      const double phase=-M_PI/N*(kx+ky+z);
      float a=plus[i],b=both?minus[i]:0.f;
      if(!both && (x==N/2 || y==N/2 || z==N/2)) a=0.f;
      if(both && (z==0 || z==N/2)) {
        // At boundary planes -k uses a wrapped integer FFT representative.
        // Each wrapped axis contributes a sign e^{i*pi}; an odd count swaps
        // the aligned and antialigned branches. Symmetrize the alias sums.
        const int m=(((N-x)%N)*N+(N-y)%N)*h+z;
        const bool swap=((x==N/2)+(y==N/2)+(z==N/2))&1;
        const float aa=swap?minus[m]:plus[m],bb=swap?plus[m]:minus[m];
        a=.5f*(a+aa);b=.5f*(b+bb);
      }
      const float d=.5f*(a-b);
      blend[i]=make_float4(.5f*(a+b),float(d*std::cos(phase)),float(d*std::sin(phase)),0.f);
    }
  return blend;
}

// Within one grid phase, all P offsets share the same first index.
// Interval Horner bounds each weight and their sum over that phase.
static int prolate_safe_atoms(const std::vector<float>& w, int order, int largestGrid, double maxCharge) {
  constexpr double epsilon = std::numeric_limits<float>::epsilon();
  double magnitude = 0.0;
  for (float coefficient : w) magnitude += std::abs(coefficient);
  const double roundoff = 16 * epsilon * magnitude;
  const double indexMargin = 8 * epsilon * (largestGrid + order);
  const auto bounds = [&](double lo, double hi) {
    const double u0 = 2 * lo - 1, u1 = 2 * hi - 1;
    double lower = w.back(), upper = lower;
    for (int k = (int)w.size() - 2; k >= 0; --k) {
      const auto ends = std::minmax({u0 * lower, u0 * upper, u1 * lower, u1 * upper});
      lower = ends.first + w[k];
      upper = ends.second + w[k];
    }
    return std::array<double, 2>{lower - roundoff, upper + roundoff};
  };
  double absolute = 0.0;
  constexpr int bins = 256;
  for (int j = 0; j < bins; ++j) {
    double sum = 0.0, sumAbs = 0.0, maximum = 0.0;
    for (int k = 0; k < order; ++k) {
      const double a = k - 0.5 * order + double(j) / bins - indexMargin;
      const double b = k - 0.5 * order + double(j + 1) / bins + indexMargin;
      const double lo = std::max(0.0, std::max(a, -b)) * 2 / order;
      const double hi = std::max(-a, b) * 2 / order;
      const auto wlim = bounds(std::clamp(lo * lo - 8 * epsilon, 0.0, 1.0),
                               std::clamp(hi * hi + 8 * epsilon, 0.0, 1.0));
      sum += wlim[0];
      const double maxAbs = std::max(-wlim[0], wlim[1]);
      sumAbs += maxAbs;
      maximum = std::max(maximum, maxAbs);
    }
    sum -= order * epsilon * sumAbs;
    if (!(sum > std::numeric_limits<float>::min()) ||
        maxCharge * kGridFix >= double(std::numeric_limits<float>::max()) * sum / 2) return 0;
    absolute = std::max(absolute, maximum / sum);
  }
  // Allow for the normalizing division, the three weight products and
  // the final round to nearest. Bound the total absolute contribution,
  // irrespective of the order of the shared atomics or the charge signs.
  const double one = std::ceil(maxCharge * kGridFix * absolute * absolute * absolute * 1.001 + 1.0);
  const double limit = std::numeric_limits<int>::max();
  return std::isfinite(one) && one <= limit ? int(limit / one) : 0;
}

Pme::Pme(const std::vector<double>& charge, std::array<int, 3> grid, double alpha, const std::array<double, 3>& box,
         const EspSplit* esp, bool optimizeProlate)
    : n_((int)charge.size()), K_(grid), dim3_(2 * (grid[2] / 2 + 1)), alpha_(alpha),
      optimizedProlate_(optimizeProlate && esp && !esp->bcc && esp->P >= 4 && esp->P <= 6) {
  if (K_[2] > kMaxK3) fail("PME grid z dimension %d exceeds %d", K_[2], kMaxK3);
  for (int d = 0; d < 3; ++d)
    if (K_[d] < 2 * kOrder) fail("PME grid dimension %d too small", K_[d]);
  volume_ = box[0] * box[1] * box[2];
  origin_ = make_float3((float)(0.5 * box[0]), (float)(0.5 * box[1]), (float)(0.5 * box[2]));
  const double sqrtC = std::sqrt(kCoulomb);
  std::vector<float> q(n_);
  double q2 = 0.0;
  for (int a = 0; a < n_; ++a) {
    q[a] = (float)(charge[a] * sqrtC);
    q2 += charge[a] * charge[a];
  }
  selfEnergy_ = -kCoulomb * alpha / std::sqrt(M_PI) * q2;
  bcc_ = esp && esp->bcc;
  if (bcc_) {
    selfEnergy_ = kCoulomb * (esp->meshSelfOffset - 0.5 * esp->farAtZero) * q2;
    // No neutralising-background energy for a net charge (OpenMM omits it; it is a constant without forces)
  } else if (esp) {
    if ((int)esp->psi.size() != kEspPsi) fail("internal: ESP psi fit size");
    selfEnergy_ = -kCoulomb * esp->A0 / esp->rc * q2;
    espYScale_ = (float)(2.0 * M_PI * esp->rc / esp->cs);
    std::vector<float> c(esp->psi.begin(), esp->psi.end());
    CUDA_CHECK(cudaMemcpyToSymbol(cEspPsi, c.data(), sizeof(float) * kEspPsi));
  }
  charge_.upload(q);
  scaled_.resize(n_);
  occupancy_.resize((size_t)K_[0] * K_[1] * K_[2]);
  occupancy_.zero();
  overflow_.resize(n_);
  overflowLen_.resize(1);
  overflowLen_.zero();
  qarr_.resize((size_t)K_[0] * K_[1] * dim3_ * (bcc_?2:1));
  std::vector<float> bm, xp;
  const double piob = alpha > 0 ? (M_PI / alpha) * (M_PI / alpha) : 0.0;
  for (int d = 0; d < 3; ++d) {
    auto v = bspline_moduli(K_[d]);
    bm.insert(bm.end(), v.begin(), v.end());
    double recip = 1.0 / box[d];
    for (int i = 0; i <= K_[d] / 2; ++i) xp.push_back((float)std::exp(-piob * recip * recip * i * i));
  }
  if (esp && !esp->bccSI.empty()) {
    bccSI_=true;espP_=esp->P;
    CUDA_CHECK(cudaMemcpyToSymbol(cSI,esp->bccSI.data(),esp->bccSI.size()*sizeof(float)));
  } else if (esp && esp->P > 0) {  // deconvolution by the prolate window's Fourier transform
    if ((int)esp->win.size() != kEspWin) fail("internal: ESP window fit size");
    espP_ = esp->P;
    if (const char* e = std::getenv("ACEMD_ESP_BRICK")) espBrick_ = std::max(1, std::atoi(e));
    bm.clear();
    for (int d = 0; d < 3; ++d)
      for (int k = 0; k < K_[d]; ++k) {
        int ks = k <= K_[d] / 2 ? k : k - K_[d];
        double ph = esp_window_ft(*esp, 2.0 * M_PI * ks / K_[d]);
        bm.push_back((float)(1.0 / (ph * ph)));
      }
    const std::vector<double> pw = cheb_to_power(esp->win), pdw = cheb_to_power(esp->dwin);
    std::vector<float> w(pw.begin(), pw.end()), dw(pdw.begin(), pdw.end());
    if (optimizedProlate_) {
      double maxCharge = 0.0;
      for (float value : q) maxCharge = std::max(maxCharge, std::abs(double(value)));
      prolateSafeAtoms_ = prolate_safe_atoms(w, espP_, std::max({K_[0], K_[1], K_[2]}), maxCharge);
    }
    float nrm = (float)esp->winNorm;
    CUDA_CHECK(cudaMemcpyToSymbol(cWin, w.data(), sizeof(float) * kEspWin));
    CUDA_CHECK(cudaMemcpyToSymbol(cDWin, dw.data(), sizeof(float) * (kEspWin - 1)));
    CUDA_CHECK(cudaMemcpyToSymbol(cWinNorm, &nrm, sizeof(float)));
  }
  if (bcc_) {
    const int N=K_[0], h=N/2+1;
    for(int d=0;d<3;++d) if (K_[d]!=esp->bccN || std::fabs(box[d]-esp->bccBox[d])>0.0001)
      fail("BCC mesh requires the lattice and box it was designed for");
    const std::vector<float>& plus=esp->bccInfluence;
    const std::vector<float>& minus=esp->bccMinus;
    const std::vector<float4> blend=bcc_blend(plus,minus,N);
    bccBlend_.upload(blend);
    designBox_ = box;
    if(const char* mode=std::getenv("ACEMD_BCC_GATHER")) bccGather_=std::atoi(mode);
    if(const char* mode=std::getenv("ACEMD_BCC_GATHER_BOX")) bccGatherBox_=std::atoi(mode);
    else if(!std::getenv("ACEMD_BCC_GATHER")) bccGatherBox_=-1;
    bccGatherProbe_=std::getenv("ACEMD_BCC_GATHER_PROBE")!=nullptr;
    if(const char* mode=std::getenv("ACEMD_BCC_SPREAD")) bccSpread_=std::atoi(mode);
    else if (bccSI_ && espP_ == 4) bccSpread_ = 3;
    if (N==32) {
      const char* mode=std::getenv("ACEMD_BCC_FFT");
      bccFFT_ = mode ? std::atoi(mode) : 2;
      if (bccFFT_ < 0 || bccFFT_ > 9) fail("ACEMD_BCC_FFT must be 0..9");
      if (bccFFT_) {
        packedScratch_.resize(32*32*32);
        packedRoots_.upload(packedmesh::make_roots(32));
        bccPackedGreen_.upload(bccmesh::prepare(blend));
      }
    }
  } else {
    bm_.upload(bm);
    exp_.upload(xp);
  }
  if (bcc_) {
    const int real=K_[0]*K_[1]*dim3_;
    int shape[3]={K_[0],K_[1],K_[2]},rin[3]={K_[0],K_[1],dim3_},cin[3]={K_[0],K_[1],dim3_/2};
    CUFFT_CHECK(cufftPlanMany(&fwd_,3,shape,rin,1,real,cin,1,real/2,CUFFT_R2C,2));
    CUFFT_CHECK(cufftPlanMany(&bwd_,3,shape,cin,1,real/2,rin,1,real,CUFFT_C2R,2));
  } else {
    CUFFT_CHECK(cufftPlan3d(&fwd_, K_[0], K_[1], K_[2], CUFFT_R2C));
    CUFFT_CHECK(cufftPlan3d(&bwd_, K_[0], K_[1], K_[2], CUFFT_C2R));
  }
  if (bcc_)
    log_printf("# PME: coherent BCC %d^3 x 2, cutoff %.3f A, %s P%d cw%g (analytical adjoint)\n",
                K_[0],esp->rc,bccSI_?"exact moment":"prolate",espP_,esp->cw);
  else if (esp && esp->P)
    log_printf("# PME (ESP): grid %d x %d x %d, split cs %.4f (eps %.1e), prolate window P %d cw %.3f\n", K_[0],
                K_[1], K_[2], esp->cs, esp->eps, esp->P, esp->cw);
  else if (esp)
    log_printf("# PME (ESP prolate split): grid %d x %d x %d, cs %.4f, eps %.1e, order %d B-spline\n", K_[0], K_[1],
                K_[2], esp->cs, esp->eps, kOrder);
  else
    log_printf("# PME: grid %d x %d x %d, alpha %.6f 1/A, order %d\n", K_[0], K_[1], K_[2], alpha, kOrder);
}

Pme::~Pme() {
  if (fwd_) cufftDestroy(fwd_);
  if (bwd_) cufftDestroy(bwd_);
}

// Share one geometry calculation between eligibility and both scatter paths.
static int spread_geometry(const CellView& cv, const Box& box, int3 K, int P,
                           float3& gs, float3& margin) {
  constexpr int BR=SPREAD_BRICK;
  gs=make_float3(K.x*box.invL.x,K.y*box.invL.y,K.z*box.invL.z);
  // For a brick starting at grid coordinate a, each atom lies in
  // [a-delta,a+BR*K/nc+delta]. Its first window index is ceil(g-P/2).
  // ceil(a+b)-ceil(a)<=ceil(b) gives the following exact conservative edge.
  // Extra floating-point margin covers cell assignment and endpoint rounding.
  margin=make_float3(cv.maxDisplacement*gs.x+8*1.192092896e-7f*K.x,
                    cv.maxDisplacement*gs.y+8*1.192092896e-7f*K.y,
                    cv.maxDisplacement*gs.z+8*1.192092896e-7f*K.z);
  return P+std::max({(int)std::ceil((double)BR*K.x/cv.nc.x+2.0*margin.x),
                    (int)std::ceil((double)BR*K.y/cv.nc.y+2.0*margin.y),
                    (int)std::ceil((double)BR*K.z/cv.nc.z+2.0*margin.z)});
}

static const void* prolate_spread_kernel(int order) {
  if (order == 4) return (const void*)esp_spread_brick<4>;
  if (order == 5) return (const void*)esp_spread_brick<5>;
  return (const void*)esp_spread_brick<6>;
}

void Pme::prepare_prolate_spread(const CellView& cv, const Box& box) {
  if (!optimizedProlate_ || !prolateSafeAtoms_ || std::getenv("ACEMD_ESP_BRICK")) return;
  constexpr int maxTilePoints = 4096;
  constexpr int threads = kProlateSpreadThreads;
  const int3 mesh = make_int3(K_[0], K_[1], K_[2]);
  float3 gs, margin;
  const int fixedTile = spread_geometry(cv, box, mesh, espP_, gs, margin);
  const auto tile = [&](int width, int grid, int cells, float travel) {
    return espP_ + int(std::ceil(double(width) * grid / cells + 2.0 * travel));
  };
  const auto plan = [&](int x, int y, int z) {
    ProlateSpreadPlan b;
    b.brick = make_int3(x, y, z);
    b.tile = make_int3(tile(x, mesh.x, cv.nc.x, margin.x), tile(y, mesh.y, cv.nc.y, margin.y),
                       tile(z, mesh.z, cv.nc.z, margin.z));
    b.grid = dim3(blocks_for(cv.nc.x, x), blocks_for(cv.nc.y, y), blocks_for(cv.nc.z, z));
    if (b.tile.x > mesh.x || b.tile.y > mesh.y || b.tile.z > mesh.z ||
        std::max({b.tile.x, b.tile.y, b.tile.z}) > maxTilePoints) return b;
    b.zStride = b.tile.z | 1;
    const size_t paddedPoints = size_t(b.tile.x) * b.tile.y * b.zStride;
    if (paddedPoints > maxTilePoints) return b;
    b.points = (int)paddedPoints;
    b.reciprocalY = (65536 + b.tile.y - 1) / b.tile.y;
    b.reciprocalZ = (65536 + b.zStride - 1) / b.zStride;
    return b;
  };
  int device;
  cudaDeviceProp property{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&property, device));
  const void* kernel = prolate_spread_kernel(espP_);
  cudaFuncAttributes attributes{};
  CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
  const auto blocks = [](const ProlateSpreadPlan& p) {
    return size_t(p.grid.x) * p.grid.y * p.grid.z;
  };
  size_t bestWork = blocks(plan(2, 2, 2)) * fixedTile * fixedTile * fixedTile;
  int bestActive = 0;
  for (int x = 2; x <= 4; ++x) for (int y = 2; y <= 4; ++y) for (int z = 2; z <= 4; ++z) {
    const auto b = plan(x, y, z);
    const size_t count = blocks(b);
    const size_t shared = size_t(b.points) * sizeof(int);
    if (!b.points || count < size_t(property.multiProcessorCount) ||
        shared + attributes.sharedSizeBytes > property.sharedMemPerBlock) continue;
    const size_t work = count * b.tile.x * b.tile.y * b.tile.z;
    if (work >= bestWork) continue;
    int active;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, shared));
    if (!active) continue;
    bestWork = work;
    bestActive = active;
    prolateSpread_ = b;
    prolateSpreadKernel_ = kernel;
  }
  if (prolateSpreadKernel_) {
    const auto& b = prolateSpread_;
    log_printf("# Prolate adaptive spread: P %d, brick %d x %d x %d, tile %d x %d x %d, "
               "%zu blocks, %d threads, %d resident blocks per SM, %d registers, %d safe atoms\n",
               espP_, b.brick.x, b.brick.y, b.brick.z, b.tile.x, b.tile.y, b.tile.z,
               blocks(b), threads, bestActive, attributes.numRegs, prolateSafeAtoms_);
  } else {
    log_printf("# Prolate adaptive spread fallback: fixed 2 x 2 x 2, cube %d, %zu blocks\n",
               fixedTile, blocks(plan(2, 2, 2)));
  }
}

bool Pme::supports_guarded_spread(const CellView& cv, const Box& box) const {
  if (!bcc_ || !bccSI_ || espP_!=4 || bccSpread_!=3 || SPREAD_BRICK!=2 || !SPREAD_CONST_GRID ||
      K_[0]!=32 || K_[1]!=32 || K_[2]!=32) return false;
  float3 gs, margin;
  return spread_geometry(cv, box, make_int3(32,32,32), espP_, gs, margin)==10;
}

bool Pme::supports_dispersion() const {
  return bcc_ && bccSI_ && espP_ == 4 && bccSpread_ == 3 && SPREAD_BRICK == 2 && SPREAD_CONST_GRID && bccFFT_ &&
         K_[0] == 32 && K_[1] == 32 && K_[2] == 32;
}

__global__ void scale_copy_kernel(int n, float* dst, const float* __restrict__ src, float f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i] * f;
}

void Pme::set_box(const std::array<double, 3>& box, cudaStream_t s) {
  volume_ = box[0] * box[1] * box[2];
  origin_ = make_float3((float)(0.5 * box[0]), (float)(0.5 * box[1]), (float)(0.5 * box[2]));
  if (!bcc_) return;
  if (dispOn_) fail("LJ-PME on the BCC mesh does not support box changes");
  const double sc = box[0] / designBox_[0];
  for (int d = 1; d < 3; ++d)
    if (std::fabs(box[d] / designBox_[d] - sc) > 1e-9 * sc) fail("the BCC mesh only supports isotropic box scaling");
  if (!blendOrig_.size()) {  // pristine copies of the design-box influence
    blendOrig_.resize(bccBlend_.size());
    CUDA_CHECK(cudaMemcpyAsync(blendOrig_.data(), bccBlend_.data(), sizeof(float4) * bccBlend_.size(), cudaMemcpyDeviceToDevice, s));
    if (bccFFT_) {
      greenOrig_.resize(bccPackedGreen_.size());
      CUDA_CHECK(cudaMemcpyAsync(greenOrig_.data(), bccPackedGreen_.data(), sizeof(float2) * bccPackedGreen_.size(), cudaMemcpyDeviceToDevice, s));
    }
    selfEnergy0_ = selfEnergy_;
  }
  selfEnergy_ = selfEnergy0_ / sc;
  const float f = (float)(1.0 / sc);
  const int nb = 4 * (int)bccBlend_.size();
  scale_copy_kernel<<<blocks_for(nb, 256), 256, 0, s>>>(nb, reinterpret_cast<float*>(bccBlend_.data()),
                                                         reinterpret_cast<const float*>(blendOrig_.data()), f);
  if (bccFFT_) {
    const int ng = 2 * (int)bccPackedGreen_.size();
    scale_copy_kernel<<<blocks_for(ng, 256), 256, 0, s>>>(ng, reinterpret_cast<float*>(bccPackedGreen_.data()),
                                                           reinterpret_cast<const float*>(greenOrig_.data()), f);
  }
  CUDA_CHECK_LAUNCH();
}

void Pme::enable_dispersion(const std::vector<float>& c, const std::vector<double>& plus, const std::vector<double>& minus,
                            double constantEnergy) {
  if (!supports_dispersion()) fail("internal: dispersion needs the production 32^3 exact-moment BCC path");
  std::vector<float> p(plus.begin(), plus.end()), m(minus.begin(), minus.end());
  const std::vector<float4> blend = bcc_blend(p, m, 32);
  bccBlendD_.upload(blend);
  bccPackedGreenD_.upload(bccmesh::prepare(blend));
  coefD_.upload(c);
  qarrD_.resize(qarr_.size());
  qarrD_.zero();
  dispConstant_ = constantEnergy;
  dispOn_ = true;
}

void Pme::guarded_spread(const CellView& cv, const Box& box, cudaStream_t s, const int* rebuild, bool onRebuild) {
  spread(cv, box, s, true, rebuild, onRebuild);
}

void Pme::finish_spread(const CellView& cv, const Box& box, float3* force, cudaStream_t s) {
  finish(cv, box, force, true, nullptr, false, 1.0f, s);
}

// When T < K, the brick origin lies between -K and K. Adding a local
// tile index less than T therefore cannot cross more than one periodic image.
static bool one_image_tile(int tile, int3 grid) {
  return tile < std::min({grid.x, grid.y, grid.z});
}

template<int P, int T>
static void launch_prolate_gather(int bricks, CellView cv, float3 gs, int3 K, int pitch,
                                  const float* grid, float scale, float3* force, int n,
                                  float3 margin, cudaStream_t stream) {
  constexpr int bytes = T * T * (T + (T % 2 == 0)) * sizeof(float);
  constexpr int BLOCK = 128;
  esp_force_brick_kernel<P, false, BLOCK, false, 0, T><<<bricks, BLOCK, bytes, stream>>>(
      cv, gs, K, pitch, grid, scale, force, n, margin);
}

template<int P>
static void launch_prolate_gather(int tile, int bricks, CellView cv, float3 gs, int3 K, int pitch,
                                  const float* grid, float scale, float3* force, int n,
                                  float3 margin, cudaStream_t stream) {
#define PROLATE_GATHER(T) case T: launch_prolate_gather<P, T>(bricks,cv, gs, K, pitch, grid, scale, force, n, margin, stream); break
  switch (tile) {
    PROLATE_GATHER(8); PROLATE_GATHER(9); PROLATE_GATHER(10); PROLATE_GATHER(11);
    PROLATE_GATHER(12); PROLATE_GATHER(13); PROLATE_GATHER(14);
  }
#undef PROLATE_GATHER
}

template<int P, int T = 0>
static void launch_prolate_spread_tile(int tile, int bricks, CellView cv, float3 gs, int3 K, int pitch,
                                       float3 margin, float* grid, cudaStream_t stream) {
  const size_t bytes = sizeof(int) * tile * tile * (tile + (tile % 2 == 0));
  esp_spread_kernel<P, T, 0, 0, false, true><<<bricks, 128, bytes, stream>>>(
      cv, SPREAD_BRICK, gs, K, tile, pitch, margin, grid);
}

template<int P>
static void launch_prolate_spread(int tile, int bricks, CellView cv, float3 gs, int3 K, int pitch,
                                  float3 margin, float* grid, cudaStream_t stream) {
  switch (tile) {
    case 10: launch_prolate_spread_tile<P, 10>(tile, bricks, cv, gs, K, pitch, margin, grid, stream); break;
    case 11: launch_prolate_spread_tile<P, 11>(tile, bricks, cv, gs, K, pitch, margin, grid, stream); break;
    case 12: launch_prolate_spread_tile<P, 12>(tile, bricks, cv, gs, K, pitch, margin, grid, stream); break;
    default: launch_prolate_spread_tile<P>(tile, bricks, cv, gs, K, pitch, margin, grid, stream); break;
  }
}

void Pme::spread(const CellView& cv, const Box& box, cudaStream_t s, bool gridCleared, const int* rebuild, bool onRebuild) {
  int3 K = make_int3(K_[0], K_[1], K_[2]);
  if (espP_) {
    const int BR=SPREAD_BRICK;
    float3 gs, margin;
    espTile_=spread_geometry(cv, box, K, espP_, gs, margin);
    const int nBlocks=((cv.nc.x+BR-1)/BR)*((cv.nc.y+BR-1)/BR)*((cv.nc.z+BR-1)/BR);
    if (!gridCleared) clear_grid(s);
    if (prolateSpreadKernel_ && !rebuild) {
      float* grid = qarr_.data();
      int pitch = dim3_, safe = prolateSafeAtoms_;
      auto cells = cv;
      auto plan = prolateSpread_;
      void* args[] = {&cells, &gs, &K, &pitch, &margin, &plan, &safe, &grid};
      CUDA_CHECK(cudaLaunchKernel(prolateSpreadKernel_, plan.grid, dim3(kProlateSpreadThreads),
                                  args, sizeof(int) * plan.points, s));
      return;
    }
    const size_t smem = sizeof(int) * espTile_ * espTile_ * espTile_;
#define SPREAD_TILE(P,T,G) esp_spread_kernel<P,T,G><<<nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,qarr_.data())
    const bool grid32 = SPREAD_CONST_GRID && K.x == 32 && K.y == 32 && K.z == 32;
    if (bcc_) {
      // Deforming retained pair anchors are included in both cosets' tile bound.
      float* q=qarr_.data();const int n=K.x*K.y*dim3_;
      if(bccSI_) {
        if(!grid32) fail("exact-moment BCC requires a 32-cubed lattice");
#define BCC_SCATTER(P,T,MODE,GRID) esp_spread_kernel<P,T,32,MODE,true><<<GRID,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q)
#define BCC_SCATTER_SELECT(P,T) do { if(bccSpread_==1) BCC_SCATTER(P,T,1,dim3(nBlocks,2)); else BCC_SCATTER(P,T,2,2*nBlocks); } while(0)
        if (espP_==4 && espTile_==10 && SPREAD_BRICK==2 && bccSpread_==3) {
          if (dispOn_) {
            float* qd=qarrD_.data();const float* cd=coefD_.data();
            if (!rebuild) bcc_spread_si4<0,true><<<2*nBlocks,128,0,s>>>(cv,gs,margin,q,nullptr,qd,cd);
            else if (onRebuild) bcc_spread_si4<1,true><<<2*nBlocks,128,0,s>>>(cv,gs,margin,q,rebuild,qd,cd);
            else bcc_spread_si4<-1,true><<<2*nBlocks,128,0,s>>>(cv,gs,margin,q,rebuild,qd,cd);
          } else if (!rebuild) bcc_spread_si4<><<<2*nBlocks,128,0,s>>>(cv,gs,margin,q);
          else if (onRebuild) bcc_spread_si4<1><<<2*nBlocks,128,0,s>>>(cv,gs,margin,q,rebuild);
          else bcc_spread_si4<-1><<<2*nBlocks,128,0,s>>>(cv,gs,margin,q,rebuild);
        } else if (espP_==3) {if(espTile_==9) BCC_SCATTER_SELECT(3,9);else BCC_SCATTER_SELECT(3,0);}
        else {if(espTile_==10) BCC_SCATTER_SELECT(4,10);else BCC_SCATTER_SELECT(4,0);}
#undef BCC_SCATTER_SELECT
#undef BCC_SCATTER
      } else if (grid32 && espTile_==10 && bccSpread_==1) {
        esp_spread_kernel<4,10,32,1><<<dim3(nBlocks,2),SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q);
      } else if (grid32 && espTile_==10 && bccSpread_==2) {
        esp_spread_kernel<4,10,32,2><<<2*nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q);
      } else if (grid32 && espTile_==10) {
        esp_spread_kernel<4,10,32><<<nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q,0.0f);
        esp_spread_kernel<4,10,32><<<nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q+n,0.5f);
      } else {
        esp_spread_kernel<4,0,0><<<nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q,0.0f);
        esp_spread_kernel<4,0,0><<<nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q+n,0.5f);
      }
    } else if (optimizedProlate_ && espTile_ <= 14 && one_image_tile(espTile_, K)) {
      switch (espP_) {
        case 4: launch_prolate_spread<4>(espTile_,nBlocks,cv,gs,K,dim3_,margin,qarr_.data(),s); break;
        case 5: launch_prolate_spread<5>(espTile_,nBlocks,cv,gs,K,dim3_,margin,qarr_.data(),s); break;
        case 6: launch_prolate_spread<6>(espTile_,nBlocks,cv,gs,K,dim3_,margin,qarr_.data(),s); break;
      }
    } else if (grid32 && espP_ == 4 && espTile_ == 10) SPREAD_TILE(4,10,32);
    else if (grid32 && espP_ == 5 && espTile_ == 11) SPREAD_TILE(5,11,32);
    else {
#define SPREAD(P) do { \
  if (espTile_ == 9 && P == 4) SPREAD_TILE(P,9,0); \
  else if (espTile_ == 10 && P == 4) SPREAD_TILE(P,10,0); \
  else if (espTile_ == 11) SPREAD_TILE(P,11,0); \
  else if (espTile_ == 13) SPREAD_TILE(P,13,0); \
  else SPREAD_TILE(P,0,0); \
} while (0)
      switch(espP_) {
        case 4: SPREAD(4); break;
        case 5: SPREAD(5); break;
        case 6: SPREAD(6); break;
        case 7: SPREAD(7); break;
        case 8: SPREAD(8); break;
        default: fail("ESP P unsupported");
      }
    }
#undef SPREAD_TILE
#undef SPREAD
    CUDA_CHECK_LAUNCH();
    return;
  }
  // sized on the first (uncaptured) evaluation; the cell grid does not change afterwards
  if ((size_t)cv.nSlots > scaled_.size()) scaled_.resize(cv.nSlots);
  int b = blocks_for(cv.nSlots, 128);
  // occupancy_ and overflowLen_ are zero here (reset at the end of the previous evaluation)
  scale_occupy_kernel<<<b, 128, 0, s>>>(cv, origin_, box, K, scaled_.data(), occupancy_.data(), overflow_.data(),
                                        overflowLen_.data());
  // every grid point is written by accumulate (the padding is not read by the in-place R2C)
  dim3 accBlock(K.z, 4), accGrid(K.x, (K.y + 3) / 4);
  accumulate_kernel<<<accGrid, accBlock, sizeof(float4) * K.z * 4, s>>>(K, dim3_, occupancy_.data(), scaled_.data(),
                                                                       qarr_.data());
  overflow_kernel<<<256, dim3(64, 2), 0, s>>>(overflow_.data(), overflowLen_.data(), scaled_.data(), K, dim3_,
                                             qarr_.data());
  CUDA_CHECK_LAUNCH();
}

void Pme::finish(const CellView& cv, const Box& box, float3* force, bool withForce, double* energy, bool withEnergy, float forceScale,
                 cudaStream_t s) {
  int3 K = make_int3(K_[0], K_[1], K_[2]);
  const bool bccfast=withForce && !withEnergy && bccFFT_;
  if(bccfast) {
#define BCC_FFT(BS,B,SHFL) bccmesh::convolve<BS,B,SHFL>(qarr_.data(),dim3_,packedScratch_.data(),bccPackedGreen_.data(),packedRoots_.data(),s)
    if(bccFFT_==1) BCC_FFT(256,4,false);
    else if(bccFFT_==2) BCC_FFT(512,4,false);
    else if(bccFFT_==3) BCC_FFT(512,8,false);
    else if(bccFFT_==4) BCC_FFT(256,8,false);
    else if(bccFFT_==5) BCC_FFT(512,4,true);
    else if(bccFFT_==6) BCC_FFT(512,8,true);
    else if(bccFFT_==7) BCC_FFT(1024,4,true);
    else if(bccFFT_==8) BCC_FFT(1024,8,true);
    else if(bccFFT_==9) bccsimt::convolve(qarr_.data(),dim3_,packedScratch_.data(),bccPackedGreen_.data(),packedRoots_.data(),s);
#undef BCC_FFT
    if (dispOn_) {  // the dispersion grid, same transform with its own influence
#define BCC_FFT_D(BS,B,SHFL) bccmesh::convolve<BS,B,SHFL>(qarrD_.data(),dim3_,packedScratch_.data(),bccPackedGreenD_.data(),packedRoots_.data(),s)
      if(bccFFT_==1) BCC_FFT_D(256,4,false);
      else if(bccFFT_==2) BCC_FFT_D(512,4,false);
      else if(bccFFT_==3) BCC_FFT_D(512,8,false);
      else if(bccFFT_==4) BCC_FFT_D(256,8,false);
      else if(bccFFT_==5) BCC_FFT_D(512,4,true);
      else if(bccFFT_==6) BCC_FFT_D(512,8,true);
      else if(bccFFT_==7) BCC_FFT_D(1024,4,true);
      else if(bccFFT_==8) BCC_FFT_D(1024,8,true);
      else bccsimt::convolve(qarrD_.data(),dim3_,packedScratch_.data(),bccPackedGreenD_.data(),packedRoots_.data(),s);
#undef BCC_FFT_D
    }
  } else {
    CUFFT_CHECK(cufftSetStream(fwd_, s));
    CUFFT_CHECK(cufftSetStream(bwd_, s));
    CUFFT_CHECK(cufftExecR2C(fwd_, qarr_.data(), reinterpret_cast<cufftComplex*>(qarr_.data())));
    if (bcc_) {
      const int n=(int)bccBlend_.size();constexpr int block=128;
      auto ks=withEnergy?bcc_mix<true>:bcc_mix<false>;
      ks<<<blocks_for(n,block),block,0,s>>>(n,K.z,bccBlend_.data(),
          reinterpret_cast<float2*>(qarr_.data()),energy);
      if (dispOn_) {  // dispersion: its energy goes to VDW (bcc_mix adds at energy + kERecip)
        CUFFT_CHECK(cufftExecR2C(fwd_, qarrD_.data(), reinterpret_cast<cufftComplex*>(qarrD_.data())));
        ks<<<blocks_for(n,block),block,0,s>>>(n,K.z,bccBlendD_.data(),reinterpret_cast<float2*>(qarrD_.data()),
            energy ? energy + (kEVdw - kERecip) : nullptr);
      }
    } else {
      int threads = ((K.z / 2 + 1 + 31) / 32) * 32;
      auto ks = withEnergy ? kspace_kernel<true> : kspace_kernel<false>;
      ks<<<dim3(K.x, K.y), threads, 0, s>>>(K, dim3_, (float)(1.0 / (M_PI * volume_)), box.invL, bm_.data(), exp_.data(), espYScale_,
                                            reinterpret_cast<float2*>(qarr_.data()), energy);
    }
  }
  if (withForce && espP_) {
    if (!bccfast) CUFFT_CHECK(cufftExecC2R(bwd_, reinterpret_cast<cufftComplex*>(qarr_.data()), qarr_.data()));
    if (dispOn_ && !bccfast) CUFFT_CHECK(cufftExecC2R(bwd_, reinterpret_cast<cufftComplex*>(qarrD_.data()), qarrD_.data()));
    const float3 gs = make_float3(K.x * box.invL.x, K.y * box.invL.y, K.z * box.invL.z);
    const int b=((cv.nc.x+1)/2)*((cv.nc.y+1)/2)*((cv.nc.z+1)/2);
    constexpr int BLOCK=FORCE_BLOCK;
    if (bcc_) {
      const float3 margin=make_float3(cv.maxDisplacement*gs.x+8*1.192092896e-7f*K.x,
                                      cv.maxDisplacement*gs.y+8*1.192092896e-7f*K.y,
                                      cv.maxDisplacement*gs.z+8*1.192092896e-7f*K.z);
      float* q=qarr_.data();const int n=K.x*K.y*dim3_;const float scal=0.5f*forceScale;
      if(bccSI_) {
        if(K.x!=32 || K.y!=32 || K.z!=32 || SPREAD_BRICK!=2) fail("exact-moment BCC requires the 32-cubed two-cell gather");
        if(espP_==4 && espTile_<=10 && bccGatherProbe_) {
          cudaStreamCaptureStatus status;
          CUDA_CHECK(cudaStreamIsCapturing(s,&status));
          if(status==cudaStreamCaptureStatusNone) {
            probe_gather_boxes(cv,gs,margin,q,scal,n_,b,s);
            bccGatherProbe_=false;
          }
        }
        if(bccGatherBox_<0) {
          bccGatherBox_ = espP_==4 && espTile_<=10 ? choose_gather_box(cv,margin,n_) : 0;
          if(bccGatherBox_>0 && !std::getenv("ACEMD_NO_CACHED_GATHER"))
            log_printf("# SI4 exact rectangular gather plan %d\n",bccGatherBox_);
        }
        if(espP_==4 && bccGatherBox_>0 && !std::getenv("ACEMD_NO_CACHED_GATHER") &&
           launch_gather_box(bccGatherBox_,cv,gs,margin,q,scal,force,n_,s)) return;
#define SI_GATHER(P,BLOCK,PAIR) bcc_gather_kernel<BLOCK,PAIR,P,true><<<b,BLOCK,0,s>>>(cv,gs,q,scal,force,n_,margin)
#define SI_GATHER_UNCACHED(P) bcc_gather_kernel<256,true,P,true,false><<<b,256,0,s>>>(cv,gs,q,scal,force,n_,margin)
#define SI_GATHER_PICK(P) do { if(espTile_>10 || std::getenv("ACEMD_NO_CACHED_GATHER")) SI_GATHER_UNCACHED(P); else if(bccGather_==1) SI_GATHER(P,128,true); else if(bccGather_==2) SI_GATHER(P,128,false); else if(bccGather_==4) SI_GATHER(P,64,false); else if(bccGather_==5) SI_GATHER(P,256,false); else SI_GATHER(P,256,true); } while(0)
        if (dispOn_) {
          if (espTile_>10 || std::getenv("ACEMD_NO_CACHED_GATHER")) fail("LJ-PME BCC dispersion needs the cached gather");
          bcc_gather_kernel<256,true,4,true,true,true><<<b,256,0,s>>>(cv,gs,q,scal,force,n_,margin,qarrD_.data(),coefD_.data());
        } else if(espP_==3) SI_GATHER_PICK(3);else SI_GATHER_PICK(4);
#undef SI_GATHER_PICK
#undef SI_GATHER_UNCACHED
#undef SI_GATHER
      } else if (SPREAD_BRICK==2 && K.x==32 && K.y==32 && K.z==32 && espTile_<=10 &&
          !std::getenv("ACEMD_NO_CACHED_GATHER")) {
#define BCH_GATHER(BLOCK,PAIR) bcc_gather_kernel<BLOCK,PAIR><<<b,BLOCK,0,s>>>(cv,gs,q,scal,force,n_,margin)
        if(bccGather_==1) BCH_GATHER(128,true);
        else if(bccGather_==2) BCH_GATHER(128,false);
        else if(bccGather_==3) BCH_GATHER(256,true);
        else if(bccGather_==4) BCH_GATHER(64,false);
        else if(bccGather_==5) BCH_GATHER(256,false);
        else {
          esp_force_brick_kernel<4,true,64,true,1><<<b,64,10*10*11*sizeof(float),s>>>(cv,gs,K,dim3_,q,scal,force,n_,margin);
          esp_force_brick_kernel<4,true,64,true,2><<<b,64,10*10*11*sizeof(float),s>>>(cv,gs,K,dim3_,q+n,scal,force,n_,margin);
        }
#undef BCH_GATHER
      } else {
        esp_force_brick_kernel<4,false,BLOCK,false,1><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,q,scal,force,n_);
        esp_force_brick_kernel<4,false,BLOCK,false,2><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,q+n,scal,force,n_);
      }
      CUDA_CHECK_LAUNCH();
      return;
    }
    if (SPREAD_BRICK==2 && espP_==4 && K.x==32 && K.y==32 && K.z==32 && espTile_<=10 &&
        !std::getenv("ACEMD_NO_CACHED_GATHER")) {
      const float3 margin=make_float3(cv.maxDisplacement*gs.x+8*1.192092896e-7f*K.x,
                                      cv.maxDisplacement*gs.y+8*1.192092896e-7f*K.y,
                                      cv.maxDisplacement*gs.z+8*1.192092896e-7f*K.z);
      // The phase origin and conservative bound are the same as in spread().
      esp_force_brick_kernel<4,true,64,true><<<b,64,10*10*11*sizeof(float),s>>>(
          cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_,margin);
      CUDA_CHECK_LAUNCH();
      return;
    }
    const int prolateTile = std::max(8, espTile_);
    if (optimizedProlate_ && SPREAD_BRICK==2 && prolateTile <= 14 && one_image_tile(prolateTile, K) &&
        !std::getenv("ACEMD_NO_CACHED_GATHER")) {
      float3 margin, gridScale;
      spread_geometry(cv, box, K, espP_, gridScale, margin);
#define PROLATE_GATHER(P) launch_prolate_gather<P>(prolateTile, b, cv, gs, K, dim3_, qarr_.data(), forceScale, force, n_, margin, s)
      switch (espP_) {
        case 4: PROLATE_GATHER(4); break;
        case 5: PROLATE_GATHER(5); break;
        case 6: PROLATE_GATHER(6); break;
      }
#undef PROLATE_GATHER
      CUDA_CHECK_LAUNCH();
      return;
    }
    if ((K.x&(K.x-1))==0&&(K.y&(K.y-1))==0&&(K.z&(K.z-1))==0) {
    switch(espP_) {
      case 4: esp_force_brick_kernel<4,true,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 5: esp_force_brick_kernel<5,true,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 6: esp_force_brick_kernel<6,true,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 7: esp_force_brick_kernel<7,true,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 8: esp_force_brick_kernel<8,true,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
    }
    }else {
    switch(espP_) {
      case 4: esp_force_brick_kernel<4,false,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 5: esp_force_brick_kernel<5,false,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 6: esp_force_brick_kernel<6,false,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 7: esp_force_brick_kernel<7,false,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
      case 8: esp_force_brick_kernel<8,false,BLOCK><<<b,BLOCK,0,s>>>(cv,gs,K,dim3_,qarr_.data(),forceScale,force,n_);break;
    }
    }
  } else if (espP_) {
    // energy only: nothing to reset
  } else if (withForce) {
    CUFFT_CHECK(cufftExecC2R(bwd_, reinterpret_cast<cufftComplex*>(qarr_.data()), qarr_.data()));
    force_kernel<<<blocks_for(cv.nSlots, 256), 256, 0, s>>>(cv, scaled_.data(), K, dim3_, box, qarr_.data(), forceScale,
                                                     force, n_, occupancy_.data(), overflowLen_.data());
  } else {
    reset_occupancy_kernel<<<blocks_for(cv.nSlots, 256), 256, 0, s>>>(cv, scaled_.data(), K, occupancy_.data(),
                                                               overflowLen_.data());
  }
  CUDA_CHECK_LAUNCH();
}

void Pme::compute(const CellView& cv, const Box& box, float3* force, bool withForce, double* energy, bool withEnergy,
                  float forceScale, cudaStream_t s, bool gridCleared) {
  spread(cv, box, s, gridCleared);
  finish(cv, box, force, withForce, energy, withEnergy, forceScale, s);
}

}  // namespace acemd
