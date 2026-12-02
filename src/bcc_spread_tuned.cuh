// Lean exact-moment BCC P4 scatter. Each CTA handles one brick and coset;
// each thread evaluates one atom's three weight vectors directly in registers.
// Keep the inherited 32-bit fixed-point sums, support bound and output layout.
// Included privately by pme.cu.
// D: also spread the LJ-PME dispersion coefficients (coef, per atom) into gridD with the same weights.
template<int T, int Guard, bool D>
__device__ __forceinline__
void spread_si4_tile(CellView cv,float3 gs,float3 margin,float* grid,const int* rebuild,
                     float* gridD,const float* __restrict__ coef) {
  // The flag is immutable after displacement. An inactive CTA never
  // reads cell memory or touches the grid, even when the other branch runs.
  if constexpr (Guard != 0) if (bool(*rebuild) != (Guard > 0)) return;
  constexpr int B=128,S=T,N=32,RS=34,RN=N*N*RS;
  __shared__ int tile[T*T*S],start[9],cell[8];
  __shared__ int tileD[D?T*T*S:1];
  const int tid=threadIdx.x,cos=blockIdx.x&1,brick=blockIdx.x>>1;
  const int nbx=(cv.nc.x+1)>>1,nby=(cv.nc.y+1)>>1;
  const int bx=brick%nbx,by=brick/nbx%nby,bz=brick/(nbx*nby);
  const float off=.5f*cos;
  const int ox=__float2int_ru(float(bx*2)*N/cv.nc.x-2.f-off-margin.x),
            oy=__float2int_ru(float(by*2)*N/cv.nc.y-2.f-off-margin.y),
            oz=__float2int_ru(float(bz*2)*N/cv.nc.z-2.f-off-margin.z);
  if(tid<8){
    const int x=bx*2+(tid&1),y=by*2+((tid>>1)&1),z=bz*2+(tid>>2);
    const bool valid=x<cv.nc.x && y<cv.nc.y && z<cv.nc.z;
    const int c=valid?x+cv.nc.x*(y+cv.nc.y*z):0;
    const int count=valid?min(cv.count[c],cv.cap):0;
    int sum=count;
#pragma unroll
    for(int d=1;d<8;d*=2){const int v=__shfl_up_sync(0xff,sum,d,8);if(tid>=d)sum+=v;}
    cell[tid]=c*cv.cap;
    start[tid]=sum-count;
    if(tid==7)start[8]=sum;
  }
  for(int k=tid;k<T*T*S;k+=B){tile[k]=0;if constexpr(D)tileD[k]=0;}
  __syncthreads();
  const int total=start[8];
  for(int base=0;base<total;base+=B){
    const int rank=base+tid;
    if(rank<total){
      int sub=0;
#pragma unroll
      for(int k=1;k<8;k++)sub+=rank>=start[k];
      const int slot=cell[sub]+rank-start[sub];
      const float4 p=cv.pos[slot];
      float x[4],y[4],z[4];
      const int mx=si_weights<4,false>(p.x*gs.x-off,x,nullptr)-ox;
      const int my=si_weights<4,false>(p.y*gs.y-off,y,nullptr)-oy;
      const int mz=si_weights<4,false>(p.z*gs.z-off,z,nullptr)-oz;
      const float charge=p.w*kGridFix;
      const int a=(mx*T+my)*S+mz;
#pragma unroll
      for(int ix=0;ix<4;ix++){
        const float qx=x[ix]*charge;
#pragma unroll
        for(int iy=0;iy<4;iy++){
          const float qxy=qx*y[iy];
#pragma unroll
          for(int iz=0;iz<4;iz++)atomicAdd(tile+a+ix*T*S+iy*S+iz,__float2int_rn(qxy*z[iz]));
        }
      }
      if constexpr(D) {
        const float cd=coef[cv.atom[slot]]*kGridFix;
        if(cd!=0.f) {
#pragma unroll
          for(int ix=0;ix<4;ix++){
            const float qx=x[ix]*cd;
#pragma unroll
            for(int iy=0;iy<4;iy++){
              const float qxy=qx*y[iy];
#pragma unroll
              for(int iz=0;iz<4;iz++)atomicAdd(tileD+a+ix*T*S+iy*S+iz,__float2int_rn(qxy*z[iz]));
            }
          }
        }
      }
    }
  }
  __syncthreads();
  for(int i=tid;i<T*T*T;i+=B){
    const int x=i/(T*T),y=i/T%T,z=i%T;
    const int val=tile[(x*T+y)*S+z];
    const int g=cos*RN+(((ox+x)&31)*N+((oy+y)&31))*RS+((oz+z)&31);
    if(val)atomicAdd(grid+g,val*kInvGridFix);
    if constexpr(D){const int vd=tileD[(x*T+y)*S+z];if(vd)atomicAdd(gridD+g,vd*kInvGridFix);}
  }
}

template<int Guard=0, bool D=false>
__global__ void __launch_bounds__(128)
bcc_spread_si4(CellView cv,float3 gs,float3 margin,float* grid,const int* rebuild=nullptr,
               float* gridD=nullptr,const float* __restrict__ coef=nullptr) {
  spread_si4_tile<10,Guard,D>(cv,gs,margin,grid,rebuild,gridD,coef);
}

template<int T, int Guard>
__global__ void __launch_bounds__(128)
bcc_spread_disp(CellView cv,float3 gs,float3 margin,float* grid,const int* rebuild,
                float* gridD,const float* __restrict__ coef) {
  spread_si4_tile<T,Guard,true>(cv,gs,margin,grid,rebuild,gridD,coef);
}
