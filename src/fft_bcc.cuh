#pragma once
#include "fft_packed.cuh"

namespace bccmesh {
using namespace packedmesh;
constexpr int N=32;

// Both real cosets are evaluated by one complex transform. Forward z/y and inverse
// y/z use the inherited N-point warp butterflies, with separate real-coset planes.
template<int BS,bool INV>
__global__ void yz(float* __restrict__ grid,int rstride,float2* __restrict__ plane,const float2* __restrict__ roots) {
  __shared__ float sr[N][N+1],si[N][N+1];
  const int x=blockIdx.x,lane=threadIdx.x&31,warp=threadIdx.x/32;
  const int rn=N*N*rstride;
  if constexpr (!INV) {
    for(int y=warp;y<N;y+=BS/32) {
      const int idx=(x*N+y)*rstride+lane;
      float2 a=make_float2(grid[idx],grid[rn+idx]),unused;
      full<N,false>(a,unused,lane,roots);
      sr[lane][y]=a.x;si[lane][y]=a.y;
    }
    __syncthreads();
  }
  for(int z=warp;z<N;z+=BS/32) {
    float2 a,unused;
    if constexpr(!INV) {
      a=make_float2(sr[z][lane],si[z][lane]);
      full<N,false>(a,unused,lane,roots);
      plane[(x*N+z)*N+lane]=a;
    } else {
      a=plane[(x*N+z)*N+lane];
      full<N,true>(a,unused,lane,roots);
      sr[z][lane]=a.x;si[z][lane]=a.y;
    }
  }
  if constexpr(INV) {
    __syncthreads();
    for(int y=warp;y<N;y+=BS/32) {
      float2 a=make_float2(sr[lane][y],si[lane][y]),unused;
      full<N,true>(a,unused,lane,roots);
      const int idx=(x*N+y)*rstride+lane;
      grid[idx]=a.x;grid[rn+idx]=a.y;
    }
  }
}

__host__ __device__ inline int neg(int l) {return reverse<N>((-reverse<N>(l))&(N-1));}

// Precompute the packed complex representation of the adjoint two-coset filter.
// A'=R*A+H*B, B'=R*B+conj(H)*A, H(-k)=conj(H(k)), Z=FFT(A+iB).
// Z'=(R+Im(H))*Z + i*Re(H)*conj(Z(-k)).  Keep only two real multipliers.
inline std::vector<float2> prepare(const std::vector<float4>& blend) {
  std::vector<float2> out(N*N*N);
  for(int z=0;z<N;++z) for(int y=0;y<N;++y) for(int x=0;x<N;++x) {
    int kx=reverse<N>(x),ky=reverse<N>(y),kz=reverse<N>(z);
    bool flip=kz>N/2;
    if(flip){kx=(-kx)&(N-1);ky=(-ky)&(N-1);kz=N-kz;}
    const float4 a=blend[(kx*N+ky)*(N/2+1)+kz];
    out[(z*N+y)*N+x]=make_float2(a.x+(flip?-a.z:a.z),a.y);
  }
  return out;
}

// Each CTA owns a y-group + its conjugate y-group, at the corresponding two z modes.
// For a power-of-two group of bit-reversed y, all negative partners lie in just
// one group: the high bits of the reversed value are the unchanged low-bit residue.
// The same-group cases (z=0 or Nyquist, some y's) use exactly one transform per line.
template<int B,bool SHFL=false>
__global__ void x_green(float2* __restrict__ plane,const float2* __restrict__ green,const float2* __restrict__ roots) {
  constexpr int groups=N/B;
  __shared__ float sr[2][N][B+1],si[2][N][B+1];
  const int y0=blockIdx.x*B,z=blockIdx.y,yp=neg(y0)&~(B-1),zp=neg(z);
  const int key=z*groups+y0/B,keyp=zp*groups+yp/B;
  if(key>keyp) return;
  const bool same=key==keyp;
  const int lane=threadIdx.x&31,warp=threadIdx.x/32;
  const int ix=threadIdx.x/B,iy=threadIdx.x&(B-1);
  auto get = [](int x,int z,int y) {return (x*N+z)*N+y;};
  float2 a=plane[get(ix,z,y0+iy)],b;
  sr[0][ix][iy]=a.x;si[0][ix][iy]=a.y;
  if(!same) {
    b=plane[get(ix,zp,yp+iy)];sr[1][ix][iy]=b.x;si[1][ix][iy]=b.y;
  }
  __syncthreads();
  a=make_float2(sr[0][lane][warp],si[0][lane][warp]);
  float2 unused;
  full<N,false>(a,unused,lane,roots);
  const int xpartner=neg(lane);
  const int ap=neg(y0+warp)&(B-1),bp=neg(yp+warp)&(B-1);
  const int q=(SHFL && !same)?ap:warp;
  if(!same) {
    b=make_float2(sr[1][lane][q],si[1][lane][q]);
    full<N,false>(b,unused,lane,roots);
  }
  const float2 ga=__ldg(green+((z*N+y0+warp)*N+lane));
  if(SHFL && !same) {
    // Partners use the same warp, in registers a and b. Only x changes
    // lane at conjugation, so no SMEM round-trip between the two FFTs.
    const float2 gb=__ldg(green+((zp*N+yp+q)*N+lane));
    const float2 ca=make_float2(__shfl_sync(0xffffffff,a.y,xpartner),__shfl_sync(0xffffffff,a.x,xpartner));
    const float2 cb=make_float2(__shfl_sync(0xffffffff,b.y,xpartner),__shfl_sync(0xffffffff,b.x,xpartner));
    a=make_float2(fmaf(ga.y,cb.x,ga.x*a.x),fmaf(ga.y,cb.y,ga.x*a.y));
    b=make_float2(fmaf(gb.y,ca.x,gb.x*b.x),fmaf(gb.y,ca.y,gb.x*b.y));
  } else {
    __syncthreads();
    sr[0][lane][warp]=a.x;si[0][lane][warp]=a.y;
    if(!same){sr[1][lane][warp]=b.x;si[1][lane][warp]=b.y;}
    __syncthreads();
    const int flip=same?0:1;
    // i*conj(X+iY)=Y+iX.
    a=make_float2(fmaf(ga.y,si[flip][xpartner][ap],ga.x*a.x),
                  fmaf(ga.y,sr[flip][xpartner][ap],ga.x*a.y));
    if(!same) {
      const float2 gb=__ldg(green+((zp*N+yp+warp)*N+lane));
      b=make_float2(fmaf(gb.y,si[0][xpartner][bp],gb.x*b.x),fmaf(gb.y,sr[0][xpartner][bp],gb.x*b.y));
    }
  }
  full<N,true>(a,unused,lane,roots);
  if(!same)full<N,true>(b,unused,lane,roots);
  __syncthreads();
  sr[0][lane][warp]=a.x;si[0][lane][warp]=a.y;
  if(!same){sr[1][lane][q]=b.x;si[1][lane][q]=b.y;}
  __syncthreads();
  plane[get(ix,z,y0+iy)]=make_float2(sr[0][ix][iy],si[0][ix][iy]);
  if(!same)plane[get(ix,zp,yp+iy)]=make_float2(sr[1][ix][iy],si[1][ix][iy]);
}

template<int BS,int B,bool SHFL=false>
inline void convolve(float* q,int stride,float2* tmp,const float2* g,const float2* roots,cudaStream_t s) {
  yz<BS,false><<<N,BS,0,s>>>(q,stride,tmp,roots);
  x_green<B,SHFL><<<dim3(N/B,N,1),N*B,0,s>>>(tmp,g,roots);
  yz<BS,true><<<N,BS,0,s>>>(q,stride,tmp,roots);
}
} // namespace bccmesh
