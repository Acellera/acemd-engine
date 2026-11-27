#pragma once
#include "fft_bcc.cuh"
#include <array>

namespace bccsimt {
using namespace bccmesh;

template<int MASK> __device__ __forceinline__ float2 exchange(float2 a,int stride) {
  if constexpr(MASK==0) return make_float2(__shfl_xor_sync(~0u,a.x,stride),__shfl_xor_sync(~0u,a.y,stride));
  else if constexpr(MASK==1) {
    const unsigned m=__activemask();
    return make_float2(__shfl_xor_sync(m,a.x,stride),__shfl_xor_sync(m,a.y,stride));
  } else {
    float2 b;
    // All calls are in warp-uniform control flow, with block width a
    // whole number of warps. Test explicit PTX without changing math.
    asm("shfl.sync.bfly.b32 %0,%2,%4,31,-1;\n\tshfl.sync.bfly.b32 %1,%3,%4,31,-1;"
         : "=f"(b.x),"=f"(b.y):"f"(a.x),"f"(a.y),"r"(stride));
    return b;
  }
}

template<int H,bool INV,int MATH>
__device__ __forceinline__ float2 phase(float2 a,int lane,const float2* roots) {
  const bool hi=lane&H;
  if constexpr(H==1) return a;
  if constexpr(H==2) {
    if(hi&&(lane&1)) {
      if constexpr(INV)return rot(a);else return make_float2(a.y,-a.x);
    }
    return a;
  }
  if constexpr(H>=4) {
    float2 w{};
    if constexpr(MATH==0) w=__ldg(roots+(hi?(lane&(H-1))*(16/H):0));
    else if constexpr(MATH==2) {
      if(!hi) return a;
      w=__ldg(roots+(lane&(H-1))*(16/H));
    }
    if constexpr(INV)w.y=-w.y;
    return mul(a,w);
  }
}

template<int H,bool INV,int MATH,int MASK,bool SIGN>
__device__ __forceinline__ float2 step(float2 a,int lane,const float2* roots) {
  if constexpr(INV) a=phase<H,INV,MATH>(a,lane,roots);
  const auto b=exchange<MASK>(a,H);
  if constexpr(SIGN) {
    const unsigned s=(unsigned(lane)&H)<<(31-__builtin_ctz((unsigned)H));
    a=make_float2(__uint_as_float(__float_as_uint(a.x)^s),__uint_as_float(__float_as_uint(a.y)^s));
  } else if(lane&H) a=make_float2(-a.x,-a.y);
  a=add(b,a);
  if constexpr(!INV) a=phase<H,INV,MATH>(a,lane,roots);
  if constexpr(INV && H<16) return step<H*2,INV,MATH,MASK,SIGN>(a,lane,roots);
  else if constexpr(!INV && H>1) return step<H/2,INV,MATH,MASK,SIGN>(a,lane,roots);
  else return a;
}

template<int BS,bool INV,int MATH,int MASK,bool SIGN,bool VEC>
__global__ void yz(float* __restrict__ q,int stride,float2* __restrict__ plane,const float2* __restrict__ roots) {
  // Original yz transform with compile-time uniform, unrolled loops.
  constexpr int N=32,H=INV?1:16;
  __shared__ float sr[N][N+1],si[N][N+1];
  const int x=blockIdx.x,lane=threadIdx.x&31,warp=threadIdx.x/32;
  const int rn=N*N*stride;
#pragma unroll
  for(int off=0;off<N;off+=BS/32) {
    const int y=warp+off;
    float2 a;
    if constexpr(INV) a=plane[(x*N+y)*N+lane];
    else {
      const int i=(x*N+y)*stride+lane;
      a=make_float2(q[i],q[i+rn]);
    }
    if constexpr(MATH>=3) { float2 u;full<N,INV>(a,u,lane,roots); }
    else a=step<H,INV,MATH,MASK,SIGN>(a,lane,roots);
    if constexpr(INV) {sr[y][lane]=a.x;si[y][lane]=a.y;}
    else {sr[lane][y]=a.x;si[lane][y]=a.y;}
  }
  __syncthreads();
#pragma unroll
  for(int off=0;off<N;off+=BS/32) {
    const int z=warp+off;
    float2 a;
    if constexpr(INV) a=make_float2(sr[lane][z],si[lane][z]);
    else a=make_float2(sr[z][lane],si[z][lane]);
    if constexpr(MATH>=3) { float2 u;full<N,INV>(a,u,lane,roots); }
    else a=step<H,INV,MATH,MASK,SIGN>(a,lane,roots);
    if constexpr(INV) {
      const int i=(x*N+z)*stride+lane;
      q[i]=a.x;q[i+rn]=a.y;
    } else plane[(x*N+z)*N+lane]=a;
  }
}

__device__ __forceinline__ int head(int k){return k<=1?k:k+(1<<(31-__clz(k-1)))-1;}

template<int B,int SCHEDULE,int MATH,int MASK,bool SIGN,int VEC>
__global__ void x_green(float2* __restrict__ plane,const float2* __restrict__ green,const float2* __restrict__ roots){
  constexpr int G=32/B,H=16/B+1;
  __shared__ float sr[2][32][B+1],si[2][32][B+1];
  __shared__ float2 sc[VEC?2:1][32][B+1];
  int zg,yg;
  if constexpr(SCHEDULE&1) {
    int u=blockIdx.x;
    if(u<2*H){zg=u/H;yg=head(u%H);}else{zg=head((u-2*H)/G+2);yg=(u-2*H)%G;}
  } else {zg=blockIdx.y;yg=blockIdx.x;}
  const int y0=yg*B,y1=neg(y0)&~(B-1),zp=neg(zg);
  const int k=zg*G+yg,p=zp*G+y1/B;
  if(k>p)return;
  const bool self=k==p;
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  const int ix=threadIdx.x/B,iy=threadIdx.x&(B-1);
  auto idx=[](int x,int z,int y){return (x*32+z)*32+y;};
  auto a=plane[idx(ix,zg,y0+iy)];
  auto b=self?make_float2(0,0):plane[idx(ix,zp,y1+iy)];
  if constexpr(VEC){sc[0][ix][iy]=a; if(!self)sc[1][ix][iy]=b;}
  else {sr[0][ix][iy]=a.x;si[0][ix][iy]=a.y;if(!self){sr[1][ix][iy]=b.x;si[1][ix][iy]=b.y;}}
  __syncthreads();
  auto load=[&](int i,int x,int y){if constexpr(VEC)return sc[i][x][y];else return make_float2(sr[i][x][y],si[i][x][y]);};
  const int q=neg(y0+warp)&(B-1), px=neg(lane);
  a=load(0,lane,warp);
  if constexpr(MATH>=3) {float2 u;full<32,false>(a,u,lane,roots);}else a=step<16,false,MATH,MASK,SIGN>(a,lane,roots);
  const float2 g=__ldg(green+((zg*32+y0+warp)*32+lane));
  if constexpr((SCHEDULE&2)==0) {
    if(!self) {
      b=load(1,lane,q);b.y=-b.y;
      auto h=__ldg(green+((zp*32+y1+q)*32+px));
      if constexpr(MATH>=3) {float2 u;full<32,false>(b,u,lane,roots);} else b=step<16,false,MATH,MASK,SIGN>(b,lane,roots);
      auto aa=make_float2(fmaf(-g.y,b.y,g.x*a.x),fmaf(g.y,b.x,g.x*a.y));
      b=make_float2(fmaf(h.y,a.y,h.x*b.x),fmaf(-h.y,a.x,h.x*b.y));
      if constexpr(MATH>=3) {float2 u;full<32,true>(b,u,lane,roots);}else b=step<1,true,MATH,MASK,SIGN>(b,lane,roots);
      b.y=-b.y;a=aa;
    } else {
      const float2 c=make_float2(__shfl_sync(~0u,a.y,px),__shfl_sync(~0u,a.x,px));
      if(q!=warp) {
        b=load(0,lane,q);b.y=-b.y;
        if constexpr(MATH>=3) {float2 u;full<32,false>(b,u,lane,roots);}else b=step<16,false,MATH,MASK,SIGN>(b,lane,roots);
      }
      a=(q==warp)?make_float2(fmaf(g.y,c.x,g.x*a.x),fmaf(g.y,c.y,g.x*a.y))
        :make_float2(fmaf(-g.y,b.y,g.x*a.x),fmaf(g.y,b.x,g.x*a.y));
    }
  } else {
    if(!self) {
      b=load(1,lane,q);
      auto h=__ldg(green+((zp*32+y1+q)*32+lane));
      if constexpr(MATH>=3) {float2 u;full<32,false>(b,u,lane,roots);} else b=step<16,false,MATH,MASK,SIGN>(b,lane,roots);
      auto ca=make_float2(__shfl_sync(~0u,a.y,px),__shfl_sync(~0u,a.x,px));
      auto cb=make_float2(__shfl_sync(~0u,b.y,px),__shfl_sync(~0u,b.x,px));
      a=make_float2(fmaf(g.y,cb.x,g.x*a.x),fmaf(g.y,cb.y,g.x*a.y));
      b=make_float2(fmaf(h.y,ca.x,h.x*b.x),fmaf(h.y,ca.y,h.x*b.y));
      if constexpr(MATH>=3) {float2 u;full<32,true>(b,u,lane,roots);}else b=step<1,true,MATH,MASK,SIGN>(b,lane,roots);
    } else {
      // Reuse the existing CTA input plane for the partner exchange.
      __syncthreads();
      if constexpr(VEC) sc[0][lane][warp]=a;else{sr[0][lane][warp]=a.x;si[0][lane][warp]=a.y;}
      __syncthreads();
      auto c=load(0,px,q);
      a=make_float2(fmaf(g.y,c.y,g.x*a.x),fmaf(g.y,c.x,g.x*a.y));
    }
  }
  if constexpr(MATH>=3) {float2 u;full<32,true>(a,u,lane,roots);}else a=step<1,true,MATH,MASK,SIGN>(a,lane,roots);
  __syncthreads();
  if constexpr(VEC){sc[0][lane][warp]=a; if(!self)sc[1][lane][q]=b;}
  else {sr[0][lane][warp]=a.x;si[0][lane][warp]=a.y;if(!self){sr[1][lane][q]=b.x;si[1][lane][q]=b.y;}}
  __syncthreads();
  plane[idx(ix,zg,y0+iy)]=load(0,ix,iy);
  if(!self)plane[idx(ix,zp,y1+iy)]=load(1,ix,iy);
}

template<int B,int S,int M,int MASK,bool SIGN,int VEC>
inline void mid(float2* p,const float2* g,const float2* r,cudaStream_t s) {
  constexpr int G=32/B,H=16/B+1;
  x_green<B,S,M,MASK,SIGN,VEC><<<(S&1)?dim3(15*G+2*H):dim3(G,32),32*B,0,s>>>(p,g,r);
}
inline void convolve(float* q,int stride,float2* plane,const float2* green,const float2* roots,cudaStream_t s) {
  // One 512-thread CTA per x plane, and exactly one CTA per active
  // conjugate-paired set of four y lines in the middle transform.
  yz<512,false,0,2,true,false><<<32,512,0,s>>>(q,stride,plane,roots);
  mid<4,3,0,2,true,1>(plane,green,roots,s);
  yz<512,true,0,2,true,false><<<32,512,0,s>>>(q,stride,plane,roots);
}
}
