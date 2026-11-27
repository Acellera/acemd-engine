// Experimental exact P4 gather for rectangular bricks; unchanged SI4 adjoints.
// Included alongside bcc_assignment.cuh. Its shape alone changes here.
// Evaluate both shifted-coset adjoints from one brick load / one force store.
template<int BLOCK, bool PAIRED, int BX, int BY, int BZ, int TX, int TY, int TZ>
__global__ void __launch_bounds__(BLOCK, 512/BLOCK)
bcc_gather_box(CellView cv, float3 gs, const float* __restrict__ grid,
                  float factor, float3* __restrict__ force,int forceN,float3 margin) {
  constexpr int P=4,N=32,RN=N*N*34,C=BX*BY*BZ;
  constexpr int S=TZ+(TZ%2==0),VOLUME=TX*TY*S,READ=TX*TY*TZ;
  static_assert(C<=32);
  constexpr unsigned CMASK=C==32 ? ~0u : ((1u<<(C%32))-1u);
  __shared__ int cstart[C+1],ccell[C],origin[2][3];
  __shared__ float tile[2][VOLUME];
  const int tid=threadIdx.x;
  const int nbx=(cv.nc.x+BX-1)/BX,nby=(cv.nc.y+BY-1)/BY;
  const int bx=blockIdx.x%nbx,by=(blockIdx.x/nbx)%nby,bz=blockIdx.x/(nbx*nby);
  if(tid<C) {
    const int x=bx*BX+tid%BX,y=by*BY+(tid/BX)%BY,z=bz*BZ+tid/(BX*BY);
    int cnt=0,cell=0;
    if(x<cv.nc.x&&y<cv.nc.y&&z<cv.nc.z) {
      cell=x+cv.nc.x*(y+cv.nc.y*z);cnt=min(cv.count[cell],cv.cap);
    }
    ccell[tid]=cell;
    int sum=cnt;
#pragma unroll
    for(int d=1;d<C;d*=2){ const int v=__shfl_up_sync(CMASK,sum,d);if(tid>=d)sum+=v; }
    cstart[tid]=sum-cnt;if(tid==C-1)cstart[C]=sum;
  }
  const float anx=(float)(bx*BX)*N/cv.nc.x-0.5f*P-margin.x;
  const float any=(float)(by*BY)*N/cv.nc.y-0.5f*P-margin.y;
  const float anz=(float)(bz*BZ)*N/cv.nc.z-0.5f*P-margin.z;
  if(tid<2) {
    const float s=.5f*tid;
    origin[tid][0]=__float2int_ru(anx-s);origin[tid][1]=__float2int_ru(any-s);origin[tid][2]=__float2int_ru(anz-s);
  }
  __syncthreads();
  for(int k=tid;k<2*READ;k+=BLOCK){
    const int c=k/READ,h=k%READ,x=h/(TY*TZ),y=(h/TZ)%TY,z=h%TZ;
    const int ox=origin[c][0],oy=origin[c][1],oz=origin[c][2];
    tile[c][(x*TY+y)*S+z]=grid[c*RN+(((ox+x)&31)*32+((oy+y)&31))*34+((oz+z)&31)];
  }
  __syncthreads();
  constexpr int RANKS=PAIRED?BLOCK/2:BLOCK;
  const int cos=PAIRED?(tid&1):0;
  const int local=PAIRED?(tid/2):tid;
  for(int rank=local;rank<cstart[C];rank+=RANKS) {
    int sub=0;
#pragma unroll
    for(int k=1;k<C;k++)sub+=rank>=cstart[k];
    const int i=ccell[sub]*cv.cap+rank-cstart[sub];
    const float4 p=cv.pos[i];
    const float3 g=make_float3(p.x*gs.x,p.y*gs.y,p.z*gs.z);
    float3 f=make_float3(0,0,0);
#pragma unroll 1
    for(int c=cos;c<(PAIRED?cos+1:2);++c){
      const float off=.5f*c;
      float wx[P],wy[P],wz[P],dx[P],dy[P],dz[P];
      int mx,my,mz;
      mx=si_weights<P,true>(g.x-off,wx,dx)-origin[c][0];
      my=si_weights<P,true>(g.y-off,wy,dy)-origin[c][1];
      mz=si_weights<P,true>(g.z-off,wz,dz)-origin[c][2];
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
