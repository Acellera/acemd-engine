#pragma once

#include "fft_bcc.cuh"

namespace bccmixed {
using namespace packedmesh;

// DIF radix-R followed by a subwarp radix-S. Frequency index k=r+R*q is
// laid out as r*S + reverse_S(q), so the subwarp transform needs no permute.
template<int R,int S> __host__ __device__ int frequency(int index) {
  return index/S + R*reverse<S>(index%S);
}
template<int R,int S> __host__ __device__ int conjugate_bin(int index) {
  const int k=(R*S-frequency<R,S>(index))%(R*S);
  return (k%R)*S + reverse<S>(k/R);
}

template<int R,int S> std::vector<float2> prepare(const std::vector<float4>& blend) {
  constexpr int N=R*S;
  std::vector<float2> out(N*N*N);
  for(int z=0;z<N;++z) for(int y=0;y<N;++y) for(int x=0;x<N;++x) {
    int kx=frequency<R,S>(x),ky=frequency<R,S>(y),kz=frequency<R,S>(z);
    const bool flip=kz>N/2;
    if(flip){kx=(-kx+N)%N;ky=(-ky+N)%N;kz=N-kz;}
    const float4 a=blend[(kx*N+ky)*(N/2+1)+kz];
    out[(z*N+y)*N+x]=make_float2(a.x+(flip?-a.z:a.z),a.y);
  }
  return out;
}

template<int R,int S> std::vector<float2> make_roots() {
  auto out=packedmesh::make_roots(S);
  constexpr double tau=6.28318530717958647692529;
  // Pad by a row to preserve alignment. The first R-1 active rows are
  // elementwise twiddles after the radix-R pass, in subwarp lane order.
  out.resize(S+R*S);
  for(int r=0;r<R;++r)for(int lane=0;lane<S;++lane){
    const double a=tau*r*lane/(R*S);
    out[S+r*S+lane]=make_float2(std::cos(a),-std::sin(a));
  }
  return out;
}

__device__ __forceinline__ float2 fma(float2 a,float s,float2 b) {
  return make_float2(fmaf(a.x,s,b.x), fmaf(a.y,s,b.y));
}

template<int R,bool INV> __device__ __forceinline__ void odd_dft(float2 (&a)[R]) {
  static_assert(R==3 || R==5);
  constexpr float sign=INV?1.f:-1.f;
  const auto s1=add(a[1],a[R-1]),d1=sub(a[1],a[R-1]);
  const auto p=a[0];
  if constexpr(R==3){
    const auto e=fma(s1,-.5f,p), o=scale(rot(d1),sign*.8660254037844386f);
    a[0]=add(p,s1); a[1]=add(e,o); a[2]=sub(e,o);
  }else{
    const auto s2=add(a[2],a[3]),d2=sub(a[2],a[3]);
    constexpr float c1=.30901699437494745f,c2=-.8090169943749474f;
    constexpr float a1=sign*.9510565162951535f,a2=sign*.5877852522924732f;
    const auto e1=fma(s2,c2,fma(s1,c1,p)),e2=fma(s2,c1,fma(s1,c2,p));
    const auto o1=rot(fma(d2,a2,scale(d1,a1))),o2=rot(fma(d2,-a1,scale(d1,a2)));
    a[0]=add(p,add(s1,s2)); a[1]=add(e1,o1); a[2]=add(e2,o2); a[3]=sub(e2,o2); a[4]=sub(e1,o1);

  }
}

template<int H,int R,int S,bool INV> __device__ __forceinline__ void subwarp_fft(float2 (&a)[R],int lane,const float2* roots){
  const bool hi=lane&H;
  float2 w;
  if constexpr(H>=4){
    w=__ldg(roots+(hi?(lane&(H-1))*(S/(2*H)):0));
    if constexpr(INV) w.y=-w.y;
  }
#pragma unroll
  for(int j=0;j<R;++j){
    auto t=a[j];
    if constexpr(INV){
      if constexpr(H>=4) t=mul(t,w);
      if constexpr(H==2) if(hi&&(lane&1))t=rot(t);
    }
    constexpr unsigned m=0xffffffffu;
    const auto r=make_float2(__shfl_xor_sync(m,t.x,H),__shfl_xor_sync(m,t.y,H));
    const unsigned sb=(unsigned(lane)&H)<<(31-__builtin_ctz(unsigned(H)));
    t=make_float2(__uint_as_float(__float_as_uint(t.x)^sb),__uint_as_float(__float_as_uint(t.y)^sb));
    t=add(r,t);
    if constexpr(!INV){
      if constexpr(H>=4) t=mul(t,w);
      if constexpr(H==2) if(hi&&(lane&1))t=make_float2(t.y,-t.x);
    }
    a[j]=t;
  }
  if constexpr(INV && H<S/2) subwarp_fft<H*2,R,S,INV>(a,lane,roots);
  if constexpr(!INV && H>1) subwarp_fft<H/2,R,S,INV>(a,lane,roots);
}

template<int R,int S,bool INV> __device__ __forceinline__ void line_fft(float2 (&a)[R],int lane,const float2* roots){
  if constexpr(INV) subwarp_fft<1,R,S,true>(a,lane,roots);
  else odd_dft<R,false>(a);
#pragma unroll
  for(int j=1;j<R;++j){
    const auto w=__ldg(roots+S+j*S+lane);
    a[j]=mul(a[j],INV?conj(w):w);
  }
  if constexpr(INV) odd_dft<R,true>(a);
  else subwarp_fft<S/2,R,S,false>(a,lane,roots);
}

template<int R,int S,int BS,bool INV,int DUP=1,int XY=0>
__global__ void yz(float* __restrict__ q,int stride,float2* __restrict__ plane,const float2* __restrict__ roots){
  constexpr int N=R*S,T=BS/S;
  static_assert((T<=N || DUP==1) && BS%32==0 && N%DUP==0);
  __shared__ float2 sh[N][N/DUP+1];
  const int x=blockIdx.x/DUP,part=blockIdx.x%DUP,l=threadIdx.x&(S-1),j0=threadIdx.x/S;
  const int rn=N*N*stride;
#pragma unroll
  for(int off=0;off<N;off+=T){
    const int i=j0+off;
    float2 a[R]{};
    if(i<N){
#pragma unroll
      for(int j=0;j<R;++j){
        const int k=j*S+l;
        if constexpr(INV)a[j]=plane[(x*N+i)*N+k];
        else{ const int v=(x*N+i)*stride+k; a[j]=make_float2(q[v],q[v+rn]); }
      }
    }
    line_fft<R,S,INV>(a,l,roots);
    if(i<N){
#pragma unroll
      for(int j=0;j<R;++j){
        const int k=j*S+l;
        if(k/(N/DUP)==part) sh[i][k%(N/DUP)]=a[j];
      }
    }
  }
  __syncthreads();
#pragma unroll
  for(int off=0;off<N/DUP;off+=T){
    const int i=j0+off;
    float2 a[R]{};
    if(i<N/DUP){
#pragma unroll
      for(int j=0;j<R;++j)a[j]=sh[j*S+l][i];
    }
    line_fft<R,S,INV>(a,l,roots);
    if(i<N/DUP){
      const int row=part*(N/DUP)+i;
#pragma unroll
      for(int j=0;j<R;++j){
        const int k=j*S+l;
        if constexpr(INV){const int v=(x*N+row)*stride+k;q[v]=a[j].x;q[v+rn]=a[j].y;}
        else plane[(x*N+row)*N+k]=a[j];
      }
    }
  }
}

// Host-built work descriptors enumerate exactly one block per pair of
// conjugate tile coordinates. Y is blocked at the small FFT's lane count.
// Within a y group the conjugation either preserves the low radix digit (0)
// or flips the digit (r != 0); both map to contiguous groups when B=S.
template<int R,int S,int B> std::vector<int4> make_tasks() {
  constexpr int N=R*S;
  static_assert(B==S);
  std::vector<int4> out;
  for(int z=0;z<N;z++)for(int y=0;y<N;y+=B){
    const int zp=conjugate_bin<R,S>(z),yp=conjugate_bin<R,S>(y)/B*B;
    if(z*N+y<=zp*N+yp)out.push_back(make_int4(z,y,zp,yp));
  }
  return out;
}

template<int R,int S,int B> __global__ void x_green(float2* __restrict__ plane,const float2* __restrict__ green,const float2* __restrict__ roots,const int4* __restrict__ tasks){
  constexpr int N=R*S,BS=B*S;
  static_assert(B==S && BS%32==0);
  __shared__ float2 sh[2][N][B+1];
  const int4 v=__ldg(tasks+blockIdx.x);
  const int z=v.x,y=v.y,zp=v.z,yp=v.w;
  const bool self=(z==zp&&y==yp);
  const int t=threadIdx.x,l=t%S,w=t/S;
  auto pidx=[](int x,int z,int y){return (x*N+z)*N+y;};
#pragma unroll
  for(int j=0;j<R;++j){
    const int i=t+j*BS, ix=i/B, iy=i%B;
    sh[0][ix][iy]=plane[pidx(ix,z,y+iy)];
    if(!self)sh[1][ix][iy]=plane[pidx(ix,zp,yp+iy)];
  }
  __syncthreads();
  const int wc=conjugate_bin<R,S>(y+w)%B;
  float2 a[R],b[R];
#pragma unroll
  for(int j=0;j<R;++j){a[j]=sh[0][j*S+l][w];if(!self)b[j]=sh[1][j*S+l][wc];}
  line_fft<R,S,false>(a,l,roots);
  if(!self)line_fft<R,S,false>(b,l,roots);
  auto apply=[](float2 g,float2 a,float2 c){
    return make_float2(fmaf(g.y,c.y,g.x*a.x),fmaf(g.y,c.x,g.x*a.y));
  };
  // Exchange conjugate frequencies through shared memory.
  __syncthreads();
#pragma unroll
  for(int j=0;j<R;++j){sh[0][j*S+l][w]=a[j];if(!self)sh[1][j*S+l][wc]=b[j];}
  __syncthreads();
#pragma unroll
  for(int j=0;j<R;++j){
    const int k=j*S+l, kc=conjugate_bin<R,S>(k);
    const float2 c=sh[!self][kc][wc],g=__ldg(green+pidx(z,y+w,k));
    if(!self){
      const float2 d=sh[0][kc][w], h=__ldg(green+pidx(zp,yp+wc,k));
      b[j]=apply(h,b[j],d);
    }
    a[j]=apply(g,a[j],c);
  }
  line_fft<R,S,true>(a,l,roots);
  if(!self)line_fft<R,S,true>(b,l,roots);
  __syncthreads();
#pragma unroll
  for(int j=0;j<R;++j){sh[0][j*S+l][w]=a[j];if(!self)sh[1][j*S+l][wc]=b[j];}
  __syncthreads();
#pragma unroll
  for(int j=0;j<R;++j){
    const int i=t+j*BS, ix=i/B,iy=i%B;
    plane[pidx(ix,z,y+iy)]=sh[0][ix][iy];
    if(!self)plane[pidx(ix,zp,yp+iy)]=sh[1][ix][iy];
  }
}

template<int R,int S,int BS,int D=1> inline void convolve(float* q,int stride,float2* p,const float2* g,const float2* roots,const int4* tasks,int taskN,cudaStream_t s){
  constexpr int N=R*S;
  yz<R,S,BS,false,D><<<N*D,BS,0,s>>>(q,stride,p,roots);
  x_green<R,S,S><<<taskN,S*S,0,s>>>(p,g,roots,tasks);
  yz<R,S,BS,true,D><<<N*D,BS,0,s>>>(q,stride,p,roots);
}
} // namespace
