#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <vector>

// Warp-level FFT building blocks (DIF forward, DIT inverse; bit-reversed spectra) for the BCC mesh's transform
// (fft_bcc.cuh).
namespace packedmesh {

template <int N> __host__ __device__ constexpr int logn() {
  static_assert(N > 1 && !(N & (N-1)));
  return N == 2 ? 1 : 1 + __builtin_ctz((unsigned)N/2);
}
template <int N> __host__ __device__ inline int reverse(int i) {
#ifdef __CUDA_ARCH__
  return __brev((unsigned)i) >> (32-logn<N>());
#else
  int r=0;
  for(int j=0;j<logn<N>();++j) r=2*r+((i>>j)&1);
  return r;
#endif
}

inline std::vector<float2> make_roots(int n) {
  std::vector<float2> h(n/2);
  constexpr double tau = 6.28318530717958647692529;
  for(int i=0;i<n/2;++i) h[i] = make_float2(std::cos(tau*i/n),-std::sin(tau*i/n));
  h[n/4] = make_float2(0,-1);
  return h;
}

__device__ __forceinline__ float2 add(float2 a,float2 b) { return make_float2(a.x+b.x,a.y+b.y); }
__device__ __forceinline__ float2 sub(float2 a,float2 b) { return make_float2(a.x-b.x,a.y-b.y); }
__device__ __forceinline__ float2 mul(float2 a,float2 b) { return make_float2(fmaf(-a.y,b.y,a.x*b.x),fmaf(a.y,b.x,a.x*b.y)); }
__device__ __forceinline__ float2 conj(float2 a) { return make_float2(a.x,-a.y); }
__device__ __forceinline__ float2 rot(float2 a) { return make_float2(-a.y,a.x); }
__device__ __forceinline__ float2 scale(float2 a,float s) { return make_float2(a.x*s,a.y*s); }

template<int N,int H,bool INV> __device__ __forceinline__ float2 twist(float2 a,int tid,const float2* roots) {
  if constexpr (H == 1) return a;
  if constexpr (H == 2) return (tid&1) ? (INV ? rot(a) : make_float2(a.y,-a.x)) : a;
  float2 w = __ldg(roots + (tid & (H-1))*(N/(2*H)));
  return mul(a,INV ? conj(w) : w);
}

template<int N,int H> __device__ __forceinline__ float2 dif(float2 a,int tid,const float2* roots) {
  const float2 b=make_float2(__shfl_xor_sync(~0u,a.x,H),__shfl_xor_sync(~0u,a.y,H));
  a=(tid&H) ? twist<N,H,false>(sub(b,a),tid,roots) : add(a,b);
  if constexpr(H > 1) return dif<N,H/2>(a,tid,roots);
  return a;
}

template<int N,int H,int M> __device__ __forceinline__ float2 dit(float2 a,int tid,const float2* roots) {
  const bool hi=(tid&H)!=0;
  // Pre-twiddle only high lanes; their low-lane partners read the twiddled values.
  if(hi) a=twist<N,H,true>(a,tid,roots);
  const float2 b=make_float2(__shfl_xor_sync(~0u,a.x,H),__shfl_xor_sync(~0u,a.y,H));
  a=hi ? sub(b,a) : add(a,b);
  if constexpr (H*2 < M) return dit<N,H*2,M>(a,tid,roots);
  return a;
}

template<int N,bool INV> __device__ __forceinline__ void full(float2& a,float2& b,int lane,const float2* roots) {
  static_assert(N==32 || N==64);
  if constexpr(!INV) {
    if constexpr(N==64) {
      float2 c=add(a,b);
      b=dif<N,16>(mul(sub(a,b),__ldg(roots+lane)),lane,roots);
      a=c;
    }
    a=dif<N,16>(a,lane,roots);
  } else {
    a=dit<N,1,32>(a,lane,roots);
    if constexpr(N==64) {
      b=mul(dit<N,1,32>(b,lane,roots),conj(__ldg(roots+lane)));
      float2 c=add(a,b);
      b=sub(a,b);
      a=c;
    }
  }
}

} // namespace packedmesh
