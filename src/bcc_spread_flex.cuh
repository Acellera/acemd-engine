// Exact SI4 charge spread on two-cell bricks (one CTA per brick and coset).
// Keep the inherited per-point fixed-point rounding and periodic grid layout.
// Each thread can visit the 4^3 stencil in a different order to decorrelate
// the destination bank for atoms in the same cell.  Included by pme.cu.
template<int Guard, int B, int T, int PAD, bool Rot>
__global__ void __launch_bounds__(B)
bcc_spread_flex(CellView cv,float3 gs,float3 margin,float3 scale,float* grid,const int* rebuild) {
  if constexpr (Guard != 0) if (bool(*rebuild) != (Guard > 0)) return;
  constexpr int S=T+PAD,N=32,RS=34,RN=N*N*RS;
  __shared__ int tile[T*T*S],start[9],cell[8],origin[3];
  const int tid=threadIdx.x,cos=blockIdx.x&1,brick=blockIdx.x>>1;
  const int nbx=(cv.nc.x+1)>>1,nby=(cv.nc.y+1)>>1;
  const int bx=brick%nbx,by=brick/nbx%nby,bz=brick/(nbx*nby);
  const float off=.5f*cos;
  if(tid<8){
    if(tid<3) {
      const float v=tid==0?float(bx*2)*scale.x-margin.x:tid==1?float(by*2)*scale.y-margin.y:float(bz*2)*scale.z-margin.z;
      origin[tid]=__float2int_ru(v-2.f-off);
    }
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
  for(int k=tid;k<T*T*S;k+=B) tile[k]=0;
  __syncthreads();
  const int ox=origin[0],oy=origin[1],oz=origin[2],total=start[8];
  const int rx=(tid>>4)&(Rot?3:0),ry=(tid>>1)&(Rot?3:0),rz=(tid>>3)&(Rot?3:0);
  auto permute=[](float* w,int r) {
    if(r&1) { float s=w[0];w[0]=w[1];w[1]=s;s=w[2];w[2]=w[3];w[3]=s; }
    if(r&2) { float s=w[0];w[0]=w[2];w[2]=s;s=w[1];w[1]=w[3];w[3]=s; }
  };
  for(int rank=tid;rank<total;rank+=B){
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
    if constexpr (Rot) { permute(x,rx);permute(y,ry);permute(z,rz); }
#pragma unroll
    for(int ix=0;ix<4;ix++){
      const float qx=x[ix]*charge;
      const int px=ix^rx;
#pragma unroll
      for(int iy=0;iy<4;iy++){
        const float qxy=qx*y[iy];
        const int py=iy^ry;
#pragma unroll
        for(int iz=0;iz<4;iz++) {
          const int addr=a+px*T*S+py*S+(iz^rz), contribution=__float2int_rn(qxy*z[iz]);
          atomicAdd(tile+addr,contribution);
        }
      }
    }
  }
  __syncthreads();
  for(int i=tid;i<T*T*T;i+=B){
    const int x=i/(T*T),y=i/T%T,z=i%T;
    const int val=tile[(x*T+y)*S+z];
    const int g=cos*RN+((bcc_grid_wrap<N>(ox+x)*N+bcc_grid_wrap<N>(oy+y))*RS+bcc_grid_wrap<N>(oz+z));
    if(val)atomicAdd(grid+g,val*kInvGridFix);
  }
}

template<int B,int T,int Pad,bool Rot>
void launch_spread_flex(CellView cv,float3 gs,float3 margin,int nBlocks,float* grid,
                        const int* rebuild,bool onRebuild,cudaStream_t s) {
  const float3 scale=make_float3(32.f/cv.nc.x,32.f/cv.nc.y,32.f/cv.nc.z);
  if(!rebuild) bcc_spread_flex<0,B,T,Pad,Rot><<<2*nBlocks,B,0,s>>>(cv,gs,margin,scale,grid,nullptr);
  else if(onRebuild) bcc_spread_flex<1,B,T,Pad,Rot><<<2*nBlocks,B,0,s>>>(cv,gs,margin,scale,grid,rebuild);
  else bcc_spread_flex<-1,B,T,Pad,Rot><<<2*nBlocks,B,0,s>>>(cv,gs,margin,scale,grid,rebuild);
}
