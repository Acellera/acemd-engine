// Immutable geometry, built on-device to preserve the exact FP origin rule
// of the corresponding gather kernel. Atom addressing and occupancy are live.
template<int BX,int BY,int BZ,int N>
__global__ void bcc_build_gather_plan(int3 nc, float3 margin, int blocks,BccGatherPlan* plans) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=blocks) return;
  constexpr int P=4;
  const int nbx=(nc.x+BX-1)/BX,nby=(nc.y+BY-1)/BY;
  const int bx=i%nbx,by=(i/nbx)%nby,bz=i/(nbx*nby);
  auto& plan=plans[i];
  for(int u=0;u<BX*BY*BZ;++u) {
    const int x=bx*BX+u%BX,y=by*BY+(u/BX)%BY,z=bz*BZ+u/(BX*BY);
    plan.cell[u]=(x<nc.x&&y<nc.y&&z<nc.z)?x+nc.x*(y+nc.y*z):-1;
  }
  const float anx=(float)(bx*BX)*N/nc.x-0.5f*P-margin.x;
  const float any=(float)(by*BY)*N/nc.y-0.5f*P-margin.y;
  const float anz=(float)(bz*BZ)*N/nc.z-0.5f*P-margin.z;
#pragma unroll
  for(int c=0;c<2;++c) {
    const float off=.5f*c;
    plan.raw[c][0]=__float2int_ru(anx-off);
    plan.raw[c][1]=__float2int_ru(any-off);
    plan.raw[c][2]=__float2int_ru(anz-off);
#pragma unroll
    for(int axis=0;axis<3;++axis) plan.wrapped[c][axis]=bcc_grid_wrap<N>(plan.raw[c][axis]);
  }
}

template<int BLOCK, bool PAIRED, int BX, int BY, int BZ, int TX, int TY, int TZ, int N>
__global__ void __launch_bounds__(BLOCK, 512/BLOCK)
bcc_gather_launch_plan(CellView cv, float3 gs, const float* __restrict__ grid,
                  float factor, float3* __restrict__ force,int forceN,const BccGatherPlan* __restrict__ plans) {
  constexpr int P=4,RS=N+2,RN=N*N*RS,C=BX*BY*BZ;
  // Even N and the N+2 row stride keep every z-pair naturally aligned.
  // One extra column suffices for the optional shift from an odd origin.
  static_assert(N%2==0);
  constexpr int ZPAIRS=(TZ+2)/2,S=2*ZPAIRS,VOLUME=TX*TY*S,READ=TX*TY*ZPAIRS;
  static_assert(C<=12);
  constexpr unsigned CMASK=(1u<<C)-1u;
  __shared__ int cstart[C+1],startSlot[C];
  __shared__ __align__(8) float tile[2][VOLUME];
  const int tid=threadIdx.x;
  const BccGatherPlan& plan=plans[blockIdx.x];
  if(tid<C) {
    const int cell=plan.cell[tid];
    const int cnt=cell<0?0:min(cv.count[cell],cv.cap);
    int sum=cnt;
#pragma unroll
    for(int d=1;d<C;d*=2){const int v=__shfl_up_sync(CMASK,sum,d);if(tid>=d)sum+=v;}
    cstart[tid]=sum-cnt;
    startSlot[tid]=cell*cv.cap-sum+cnt;
    if(tid==C-1)cstart[C]=sum;
  }
  for(int k=tid;k<2*READ;k+=BLOCK){
    const int c=k/READ,h=k%READ,x=h/(TY*ZPAIRS),y=(h/ZPAIRS)%TY,z=2*(h%ZPAIRS);
    const int ix=plan.wrapped[c][0]+x,iy=plan.wrapped[c][1]+y;
    const int iz=(plan.wrapped[c][2]&~1)+z;
    // The cached base is periodic. No aligned pair crosses a mesh seam, and
    // these tile extents (including padding) are at most N.
    const int g=c*RN+(((ix<N?ix:ix-N)*N+(iy<N?iy:iy-N))*RS+(iz<N?iz:iz-N));
    float* dst=tile[c]+(x*TY+y)*S+z;
#if __CUDA_ARCH__ >= 800
    {
      const unsigned sh=(unsigned)__cvta_generic_to_shared(dst);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sh),"l"(grid+g) : "memory");
    }
#else
    dst[0]=grid[g];dst[1]=grid[g+1];
#endif
  }
#if __CUDA_ARCH__ >= 800
  // Wait for each producer before making the entire cache visible to the CTA.
  asm volatile("cp.async.wait_all;" ::: "memory");
#endif
  __syncthreads();
  constexpr int RANKS=PAIRED?BLOCK/2:BLOCK;
  const int cos=PAIRED?(tid&1):0;
  const int local=PAIRED?(tid/2):tid;
  for(int rank=local;rank<cstart[C];rank+=RANKS) {
    int sub=0;
#pragma unroll
    for(int k=1;k<C;k++)sub+=rank>=cstart[k];
    const int i=startSlot[sub]+rank;
    const float4 p=cv.pos[i];
    const float3 g=make_float3(p.x*gs.x,p.y*gs.y,p.z*gs.z);
    float3 f=make_float3(0,0,0);
#pragma unroll 1
    for(int c=cos;c<(PAIRED?cos+1:2);++c){
      const float off=.5f*c;
      float wx[P],wy[P],wz[P],dx[P],dy[P],dz[P];
      int mx,my,mz;
      mx=si_weights<P,true>(g.x-off,wx,dx)-plan.raw[c][0];
      my=si_weights<P,true>(g.y-off,wy,dy)-plan.raw[c][1];
      mz=si_weights<P,true>(g.z-off,wz,dz)-(plan.raw[c][2]&~1);
      for(int ix=0;ix<P;++ix){
        float tx=0,ty=0,tzz=0;
#pragma unroll
        for(int iy=0;iy<P;++iy){
          const float* q=tile[c]+((mx+ix)*TY+my+iy)*S+mz;
          float t=0,tz=0;
#pragma unroll
          for(int iz=0;iz<P;++iz){const float v=q[iz];t+=wz[iz]*v;tz+=dz[iz]*v;}
          tx+=wy[iy]*t;ty+=dy[iy]*t;tzz+=wy[iy]*tz;
        }
        f.x+=dx[ix]*tx;f.y+=wx[ix]*ty;f.z+=wx[ix]*tzz;
      }
    }
    if constexpr(PAIRED){
      const unsigned mask=__activemask();
      f.x+=__shfl_xor_sync(mask,f.x,1);f.y+=__shfl_xor_sync(mask,f.y,1);f.z+=__shfl_xor_sync(mask,f.z,1);
    }
    if(!PAIRED||cos==0){
      const float s=factor*p.w;
      soa_store(force,forceN,cv.atom[i],make_float3(s*f.x*gs.x,s*f.y*gs.y,s*f.z*gs.z));
    }
  }
}
