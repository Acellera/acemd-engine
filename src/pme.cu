#include <limits>
#include <type_traits>
#define SPREAD_BRICK 2
#define SPREAD_BLOCK 256
#define SPREAD_CHUNK 256
#define FORCE_BLOCK 256
#include "pme.hpp"
#include <type_traits>
#include "fft_packed.cuh"
#include "fft_bcc.cuh"
#include "fft_bcc_simt.cuh"

#include <cstdlib>
#include <algorithm>

#include <cmath>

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

// One block per brick of BR^3 cells: the brick's atoms are spread into a shared-memory tile
// (P^3 points each) accumulated as 32-bit fixed point (native shared integer atomics; float ones
// are compare-and-swap loops), then the tile is added to the global grid (global float atomics,
// nonzero points). Atoms are taken one cell at a time (<= 64), weights computed in parallel.
constexpr int kSpreadChunk = SPREAD_CHUNK;
constexpr float kGridFix = 262144.0f, kInvGridFix = 1.0f / 262144.0f;  // 2^18
#ifndef SPREAD_CONST_GRID
#define SPREAD_CONST_GRID 1
#endif
#ifndef SPREAD_PREFIX
#define SPREAD_PREFIX 0
#endif

template <int P, int TILE=0, int GRID=0, int BAT=0, bool SI=false>
__global__ void __launch_bounds__(SPREAD_BLOCK) esp_spread_kernel(CellView cv, int unusedBR, float3 gs, int3 gridShape, int Targ, int zStride, float3 margin,
                                                         float* grid, float offset = 0.0f) {
  constexpr int BR=SPREAD_BRICK;
  const int3 K = GRID ? make_int3(GRID, GRID, GRID) : gridShape;
  const int dim3 = GRID ? 2 * (GRID / 2 + 1) : zStride;
  const int T=TILE?TILE:Targ;
  const int brick= BAT==2 ? (int)blockIdx.x>>1 : (int)blockIdx.x;
  if constexpr(BAT) {
    const int cos=BAT==2 ? blockIdx.x&1 : blockIdx.y;
    offset=0.5f*cos;
    grid+=cos*K.x*K.y*dim3;
  }
  extern __shared__ int itile[];
  __shared__ float wts[kSpreadChunk][3][P];
  __shared__ int m0s[kSpreadChunk][3];
  const int tid = threadIdx.x, nt = SPREAD_BLOCK;
  const int nb[3] = {(cv.nc.x + BR - 1) / BR, (cv.nc.y + BR - 1) / BR, (cv.nc.z + BR - 1) / BR};
  const int br[3] = {brick % nb[0], (brick / nb[0]) % nb[1], brick / (nb[0] * nb[1])};
  for (int k = tid; k < T * T * T; k += nt) itile[k] = 0;
  const int Kd[3] = {K.x, K.y, K.z}, ncd[3] = {cv.nc.x, cv.nc.y, cv.nc.z};
  int O[3];
#pragma unroll
  for (int d = 0; d < 3; ++d) O[d] = (int)ceilf((float)(br[d] * BR) * Kd[d] / ncd[d] - 0.5f * P - offset - (d==0?margin.x:d==1?margin.y:margin.z));
  // Atoms of the whole brick at once (in chunks of kSpreadChunk): per-cell counts and prefix.
  __shared__ int cstart[28], ccell[27];
  constexpr int nsub = BR * BR * BR;  // <= 27
#if SPREAD_PREFIX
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
#else
  if (tid == 0) {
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
#endif
  __syncthreads();
  const int total = cstart[nsub];
  for (int base = 0; base < total; base += kSpreadChunk) {
    const int n = min(kSpreadChunk, total - base);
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
        int* col = &itile[((m0s[a][0] + ix) * T + (m0s[a][1] + iy)) * T + m0s[a][2]];
#pragma unroll
        for (int iz = 0; iz < P; ++iz) atomicAdd(col + iz, __float2int_rn(vxy * wz[iz]));
      }
    }
  }
  __syncthreads();
  for (int k = tid; k < T * T * T; k += nt) {
    const int iv = itile[k];
    if (iv == 0) continue;
    const int ix = k / (T * T), iy = (k / T) % T, iz = k % T;
    constexpr bool pow2 = GRID > 0 && (GRID & (GRID - 1)) == 0;
    const int gx = pow2 ? (O[0] + ix) & (GRID - 1) : wrap_index(O[0] + ix, K.x);
    const int gy = pow2 ? (O[1] + iy) & (GRID - 1) : wrap_index(O[1] + iy, K.y);
    const int gz = pow2 ? (O[2] + iz) & (GRID - 1) : wrap_index(O[2] + iz, K.z);
    atomicAdd(&grid[((size_t)gx * K.y + gy) * dim3 + gz], iv * kInvGridFix);
  }
}

#include "bcc_spread_tuned.cuh"
#include "bcc_rectangular.cuh"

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
template<int P, bool POW2=false, int BLOCK=128, bool CACHED_P4=false, int COS=0>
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
  constexpr int T=10, PITCH=11;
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
    const int gx = CACHED_P4 ? mx+ix-ox : (POW2 ? ((mx + ix) & (K.x - 1)) : wrap_index(mx + ix, K.x));
    float tx=0,ty=0,tzz=0;
#pragma unroll
    for (int iy = 0; iy < P; ++iy) {
      const int gy=CACHED_P4 ? my+iy-oy : (POW2 ? ((my+iy)&(K.y-1)) : wrap_index(my+iy,K.y));
      float t=0,tz=0;
      const float* row = CACHED_P4 ? tile+(gx*T+gy)*PITCH : grid+((size_t)gx*K.y+gy)*dim3;
#pragma unroll
      for (int iz = 0; iz < P; ++iz) {
        const int gz = CACHED_P4 ? mz+iz-oz : (POW2 ? ((mz+iz)&(K.z-1)) : wrap_index(mz+iz,K.z));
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

// The half-grid coset shift uses each axis's own Fourier phase.
static std::vector<float4> rectangular_bcc_blend(const std::vector<float>& plus, const std::vector<float>& minus,
                                                const std::array<int,3>& grid) {
  const auto [nx,ny,nz]=grid;
  const int hx=nx/2, hy=ny/2, hz=nz/2, dz=hz+1;
  if (plus.size()!=size_t(nx)*ny*dz || minus.size()!=plus.size())
    fail("rectangular BCC influence size does not match the grid");
  std::vector<float4> blend(plus.size());
  for (int x=0;x<nx;++x) for (int y=0;y<ny;++y) for (int z=0;z<dz;++z) {
    const size_t i=(size_t(x)*ny+y)*dz+z;
    const int kx=x<=hx ? x : x-nx, ky=y<=hy ? y : y-ny;
    const double phase=-M_PI*(double(kx)/nx+double(ky)/ny+double(z)/nz);
    float a=plus[i], b=minus[i];
    if (z==0 || z==hz) {
      const size_t m=(size_t((nx-x)%nx)*ny+(ny-y)%ny)*dz+z;
      const bool swap=((x==hx)+(y==hy)+(z==hz))&1;
      a=.5f*(a+(swap?minus[m]:plus[m]));
      b=.5f*(b+(swap?plus[m]:minus[m]));
    }
    const float d=.5f*(a-b);
    blend[i]=make_float4(.5f*(a+b),float(d*std::cos(phase)),float(d*std::sin(phase)),0.f);
  }
  return blend;
}

Pme::Pme(const std::vector<double>& charge, std::array<int, 3> grid, double alpha, const std::array<double, 3>& box,
         const EspSplit* esp)
    : n_((int)charge.size()), K_(grid), dim3_(2 * (grid[2] / 2 + 1)), alpha_(alpha) {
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
    float nrm = (float)esp->winNorm;
    CUDA_CHECK(cudaMemcpyToSymbol(cWin, w.data(), sizeof(float) * kEspWin));
    CUDA_CHECK(cudaMemcpyToSymbol(cDWin, dw.data(), sizeof(float) * (kEspWin - 1)));
    CUDA_CHECK(cudaMemcpyToSymbol(cWinNorm, &nrm, sizeof(float)));
  }
  if (bcc_) {
    const bool cubic32=K_==std::array<int,3>{32,32,32};
    for(int d=0;d<3;++d) if (K_[d]!=esp->bccGrid[d] || std::fabs(box[d]-esp->bccBox[d])>0.0001)
      fail("BCC mesh requires the lattice and box it was designed for");
    const std::vector<float>& plus=esp->bccInfluence;
    const std::vector<float>& minus=esp->bccMinus;
    const std::vector<float4> blend=cubic32 ? bcc_blend(plus,minus,32) : rectangular_bcc_blend(plus,minus,K_);
    bccBlend_.upload(blend);
    designBox_ = box;
    if(const char* mode=std::getenv("ACEMD_BCC_GATHER")) bccGather_=std::atoi(mode);
    if(const char* mode=std::getenv("ACEMD_BCC_GATHER_BOX")) bccGatherBox_=std::atoi(mode);
    else if(!std::getenv("ACEMD_BCC_GATHER")) bccGatherBox_=-1;
    bccGatherProbe_=std::getenv("ACEMD_BCC_GATHER_PROBE")!=nullptr;
    if(const char* mode=std::getenv("ACEMD_BCC_SPREAD")) bccSpread_=std::atoi(mode);
    else if (bccSI_ && espP_ == 4) bccSpread_ = 3;
    if (cubic32) {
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
  if (bcc_ && K_!=std::array<int,3>{32,32,32})
    log_printf("# PME: coherent BCC %d x %d x %d x 2, cutoff %.3f A, exact moment P%d (analytical adjoint)\n",
               K_[0],K_[1],K_[2],esp->rc,espP_);
  else if (bcc_)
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

static RectangularBccBrick rectangular_brick(int3 cells, int3 nc, int3 grid, float3 margin) {
  const auto edge = [](int width, int n, int k, float m) { return 4 + int(std::ceil(width * double(k) / n + 2.0 * m)); };
  const int3 tile = make_int3(edge(cells.x, nc.x, grid.x, margin.x), edge(cells.y, nc.y, grid.y, margin.y),
                            edge(cells.z, nc.z, grid.z, margin.z));
  if (tile.x > grid.x || tile.y > grid.y || tile.z > grid.z || std::max({tile.x, tile.y, tile.z}) > 64) return {};
  const int pitch = tile.z | 1;
  return {cells, tile, tile.x * tile.y * pitch, pitch,
          (65536 + tile.y - 1) / tile.y, (65536 + pitch - 1) / pitch};
}

static RectangularBccLaunch rectangular_plan(const void* kernel, RectangularBccBrick b, int3 nc, int threads, bool spread) {
  const int x = (spread ? 2 : 1) * blocks_for(nc.x, b.cells.x);
  return {b, dim3(x, blocks_for(nc.y, b.cells.y), blocks_for(nc.z, b.cells.z)), kernel,
          threads, size_t(spread ? 1 : 2) * b.points * sizeof(int)};
}

static int rectangular_blocks(const RectangularBccLaunch& p) { return p.grid.x * p.grid.y * p.grid.z; }
static int rectangular_volume(const RectangularBccBrick& b) { return b.tile.x * b.tile.y * b.tile.z; }

static int rectangular_residency(const RectangularBccLaunch& p, const cudaDeviceProp& device) {
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaFuncGetAttributes(&attr, p.kernel));
  if (p.shared + attr.sharedSizeBytes > device.sharedMemPerBlock) return 0;
  int active;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, p.kernel, p.threads, p.shared));
  return active;
}

// A phase sample is at most half an interval away. Bound the exact-moment
// window between samples by its largest derivative and allow for FP32 rounding.
static int rectangular_safe_atoms(const std::vector<double>& charges, const std::vector<float>& w) {
  if (w.size() != 5) return 0;
  const double v = w[0], a = .125 - .75 * v, b = .25 * v - .125;
  const double ga = std::abs(w[1]) + std::abs(w[3]), et = std::abs(w[2]) + std::abs(w[4]);
  const double srDerivative = 8 * ga + 4 * std::abs(w[3]) + .5;
  const double tpBound = et + std::abs(a) + std::abs(b);
  const double trDerivative = 2 * tpBound + 8 * et + 4 * (std::abs(w[4]) + std::abs(b));
  const double derivative = 1 + 1.5 * (srDerivative + trDerivative);
  double maximum = 0;
  constexpr int intervals = 1024;
  for (int i = 0; i <= intervals; ++i) {
    const double t = double(i) / intervals, x = 2 * t - 1, r = x * x, h = (1 - r) * (1 - r);
    const double sr = h * (w[1] + r * w[3]) + .5 * (t * (t - 1) + v);
    const double tr = x * (h * (w[2] + r * w[4]) + b * r + a);
    const double am = .5 * (sr + tr), dp = .5 * (sr - tr);
    maximum = std::max({maximum, std::abs(am), std::abs(dp), std::abs(1-t-2*am+dp), std::abs(t+am-2*dp)});
  }
  constexpr double roundoff = 1024 * std::numeric_limits<float>::epsilon();
  maximum += derivative * (.5 / intervals + roundoff) + roundoff * (1 + ga + tpBound + std::abs(v));
  double largest = 0;
  const double scale = std::sqrt(kCoulomb);
  for (double q : charges) largest = std::max(largest, std::abs(double(float(q * scale))));
  const double one = std::ceil(1.001 * largest * kGridFix * maximum * maximum * maximum + 1);
  const double limit = std::numeric_limits<int>::max();
  if (!std::isfinite(one) || one > limit || largest * kGridFix > std::numeric_limits<float>::max()) return 0;
  return int(limit / one);
}

void Pme::prepare_rectangular(const CellView& cv, const Box& box, const std::vector<double>& charges,
                              const std::vector<float>& window) {
  if (!bcc_ || !bccSI_ || espP_ != 4 || K_ == std::array<int,3>{32,32,32} || SPREAD_BRICK != 2) return;
  int device;
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  const int sms = properties.multiProcessorCount;
  const int3 grid = make_int3(K_[0], K_[1], K_[2]);
  float3 gs, margin;
  const int extent = std::max(8, spread_geometry(cv, box, grid, 4, gs, margin));
  const int baseBlocks = blocks_for(cv.nc.x, 2) * blocks_for(cv.nc.y, 2) * blocks_for(cv.nc.z, 2);
  const int baseWork = baseBlocks * extent * extent * extent;

  {
    rectangularSafeAtoms_ = rectangular_safe_atoms(charges, window);
    constexpr int threads = kRectangularSpreadThreads;
    const void* kernel = reinterpret_cast<const void*>(bcc_spread_rectangular_adaptive);
    constexpr int maxPoints = 4096;
    int best = baseWork, resident = 0;
    if (rectangularSafeAtoms_) for (int x = 2; x <= 4; ++x) for (int y = 2; y <= 4; ++y) for (int z = 2; z <= 4; ++z) {
      const auto brick = rectangular_brick(make_int3(x,y,z), cv.nc, grid, margin);
      if (!brick.points || brick.points > maxPoints) continue;
      const auto p = rectangular_plan(kernel, brick, cv.nc, threads, true);
      const int blocks = rectangular_blocks(p);
      if (blocks < sms) continue;
      const int work = (blocks / 2) * rectangular_volume(brick);
      if (work >= baseWork || work > best) continue;
      const int active = rectangular_residency(p, properties);
      if (!active || (work == best && active <= resident)) continue;
      best = work;
      resident = active;
      rectangularSpread_ = p;
    }
    if (rectangularSpread_.kernel) {
      const auto b = rectangularSpread_.brick;
      log_printf("# BCC adaptive spread: brick %d x %d x %d, tile %d x %d x %d, %d blocks, %d threads, "
                 "%zu B shared, %d resident blocks per SM, %d safe atoms\n",
                 b.cells.x, b.cells.y, b.cells.z, b.tile.x, b.tile.y, b.tile.z, rectangular_blocks(rectangularSpread_),
                 threads, rectangularSpread_.shared, resident, rectangularSafeAtoms_);
    }
  }
  if (!std::getenv("ACEMD_NO_CACHED_GATHER")) {
    constexpr int threads = kRectangularGatherThreads;
    const void* kernel = reinterpret_cast<const void*>(bcc_gather_rectangular_rows);
    const double population = double(n_) / (cv.nc.x * cv.nc.y * cv.nc.z);
    double best = std::numeric_limits<double>::infinity();
    int resident = 0;
    for (int x = 1; x <= 4; ++x) for (int y = 1; y <= 4; ++y) for (int z = 1; z <= 4; ++z) {
      const auto brick = rectangular_brick(make_int3(x,y,z), cv.nc, grid, margin);
      if (!brick.points || brick.tile.z > 16 || brick.points > 4096) continue;
      const auto p = rectangular_plan(kernel, brick, cv.nc, threads, false);
      const int blocks = rectangular_blocks(p);
      if (blocks < sms || blocks * rectangular_volume(brick) > baseWork) continue;
      const int active = rectangular_residency(p, properties);
      if (!active) continue;
      const int busiest = blocks_for(blocks, sms);
      const int residentWork = std::min(busiest, active);
      const double atoms = population * x * y * z;
      const int waves = blocks_for(busiest, active);
      const double load = 2.0 * rectangular_volume(brick) * busiest / std::min(16, threads / 32 * residentWork);
      const double adjoint = atoms * busiest / std::min(256, 32 * residentWork);
      const double cost = load + 25 * adjoint + 8 * waves * std::ceil(atoms / threads);
      if (cost >= best) continue;
      best = cost;
      resident = active;
      rectangularGather_ = p;
    }
    if (rectangularGather_.kernel) {
      const auto b = rectangularGather_.brick;
      log_printf("# BCC row gather: brick %d x %d x %d, tile %d x %d x %d, %d blocks, %d threads, "
                 "%zu B shared, %d resident blocks per SM\n",
                 b.cells.x, b.cells.y, b.cells.z, b.tile.x, b.tile.y, b.tile.z, rectangular_blocks(rectangularGather_),
                 threads, rectangularGather_.shared, resident);
    }
  }
}

static void launch_rectangular(const RectangularBccLaunch& plan, cudaStream_t stream, void** args, bool priority) {
  if (priority) {
    int normal, high;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&normal, &high));
    if (normal != high) {
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributePriority;
      attribute.val.priority = normal;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = plan.grid;
      cfg.blockDim = dim3(plan.threads);
      cfg.dynamicSmemBytes = plan.shared;
      cfg.stream = stream;
      cfg.attrs = &attribute;
      cfg.numAttrs = 1;
      CUDA_CHECK(cudaLaunchKernelExC(&cfg, plan.kernel, args));
      return;
    }
  }
  CUDA_CHECK(cudaLaunchKernel(plan.kernel, plan.grid, dim3(plan.threads), args, plan.shared, stream));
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

void Pme::spread(const CellView& cv, const Box& box, cudaStream_t s, bool gridCleared, const int* rebuild, bool onRebuild) {
  int3 K = make_int3(K_[0], K_[1], K_[2]);
  if (espP_) {
    const int BR=SPREAD_BRICK;
    float3 gs, margin;
    espTile_=spread_geometry(cv, box, K, espP_, gs, margin);
    const int nBlocks=((cv.nc.x+BR-1)/BR)*((cv.nc.y+BR-1)/BR)*((cv.nc.z+BR-1)/BR);
    if (!gridCleared) clear_grid(s);
    const size_t smem = sizeof(int) * espTile_ * espTile_ * espTile_;
#define SPREAD_TILE(P,T,G) esp_spread_kernel<P,T,G><<<nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,qarr_.data())
    const bool grid32 = SPREAD_CONST_GRID && K.x == 32 && K.y == 32 && K.z == 32;
    if (bcc_) {
      // Deforming retained pair anchors are included in both cosets' tile bound.
      float* q=qarr_.data();const int n=K.x*K.y*dim3_;
      if (bccSI_ && !(K.x==32 && K.y==32 && K.z==32)) {
        if (espP_!=4 || SPREAD_BRICK!=2) fail("rectangular BCC requires the two-cell P4 brick");
        if (rectangularSpread_.kernel && !rebuild) {
          auto cells = cv;
          auto brick = rectangularSpread_.brick;
          int pitch = dim3_, safe = rectangularSafeAtoms_;
          void* args[] = {&cells, &gs, &margin, &K, &pitch, &brick, &safe, &q};
          launch_rectangular(rectangularSpread_, s, args, false);
        } else if (!launch_rectangular_tile(espTile_,K,[&](auto tile) {
          bcc_spread_rectangular<tile.value><<<2*nBlocks,128,0,s>>>(cv,gs,margin,K,dim3_,q);
        })) {
          esp_spread_kernel<4,0,0,2,true><<<2*nBlocks,SPREAD_BLOCK,smem,s>>>(cv,BR,gs,K,espTile_,dim3_,margin,q);
        }
      } else if(bccSI_) {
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
      if (bccSI_ && !(K.x==32 && K.y==32 && K.z==32)) {
        auto cells = cv;
        auto gridScale = gs, tileMargin = margin;
        auto factor = scal;
        int pitch = dim3_, stride = n_;
        if (rectangularGather_.kernel && !std::getenv("ACEMD_NO_CACHED_GATHER")) {
          auto brick = rectangularGather_.brick;
          void* args[] = {&cells, &gridScale, &tileMargin, &K, &pitch, &brick, &q, &factor, &force, &stride};
          launch_rectangular(rectangularGather_, s, args, true);
        } else if (std::getenv("ACEMD_NO_CACHED_GATHER") || !launch_rectangular_tile(espTile_,K,[&](auto tile) {
          bcc_gather_rectangular<tile.value><<<b,256,0,s>>>(cv,gs,margin,K,dim3_,q,scal,force,n_);
        })) {
          bcc_gather_rectangular<0><<<b,256,0,s>>>(cv,gs,margin,K,dim3_,q,scal,force,n_);
        }
      } else if(bccSI_) {
        if(SPREAD_BRICK!=2) fail("exact-moment BCC requires the 32-cubed two-cell gather");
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
