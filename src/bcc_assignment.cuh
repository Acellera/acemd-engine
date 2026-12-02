// Included inside the translation unit's private namespace after esp_weights.

// Evaluate both shifted-coset adjoints from one brick load / one force store.
// D: also gather the LJ-PME dispersion potential (gridD) for the coefficients coef, with the same weights.
template<int BLOCK, bool PAIRED, int P, bool SI, bool CACHE, bool D, int T>
__device__ __forceinline__
void gather_bcc_tile(CellView cv, float3 gs, const float* __restrict__ grid,
                     float factor, float3* __restrict__ force,int forceN,float3 margin,
                     const float* __restrict__ gridD,const float* __restrict__ coef) {
  constexpr int S=T|1,VOLUME=CACHE?T*T*S:1,N=32,RN=N*N*34;
  __shared__ int cstart[9],ccell[8],origin[2][3];
  __shared__ float tile[2][VOLUME];
  __shared__ float tileD[D?2:1][D?VOLUME:1];
  const int tid=threadIdx.x;
  const int nbx=(cv.nc.x+1)/2,nby=(cv.nc.y+1)/2;
  const int bx=blockIdx.x%nbx,by=(blockIdx.x/nbx)%nby,bz=blockIdx.x/(nbx*nby);
  if(tid<8) {
    const int x=bx*2+(tid&1),y=by*2+((tid>>1)&1),z=bz*2+(tid>>2);
    int cnt=0,cell=0;
    if(x<cv.nc.x&&y<cv.nc.y&&z<cv.nc.z) {
      cell=x+cv.nc.x*(y+cv.nc.y*z);cnt=min(cv.count[cell],cv.cap);
    }
    ccell[tid]=cell;
    int sum=cnt;
#pragma unroll
    for(int d=1;d<8;d*=2){ const int v=__shfl_up_sync(0xff,sum,d,8);if(tid>=d)sum+=v; }
    cstart[tid]=sum-cnt;if(tid==7)cstart[8]=sum;
  }
  const float anx=(float)(bx*2)*N/cv.nc.x-0.5f*P-margin.x;
  const float any=(float)(by*2)*N/cv.nc.y-0.5f*P-margin.y;
  const float anz=(float)(bz*2)*N/cv.nc.z-0.5f*P-margin.z;
  if constexpr(CACHE) if(tid<2) {
    const float s=.5f*tid;
    origin[tid][0]=__float2int_ru(anx-s);origin[tid][1]=__float2int_ru(any-s);origin[tid][2]=__float2int_ru(anz-s);
  }
  __syncthreads();
  if constexpr(CACHE) {
    for(int k=tid;k<2*T*T*T;k+=BLOCK){
      const int c=k/(T*T*T), h=k%(T*T*T),x=h/(T*T),y=(h/T)%T,z=h%T;
      const int ox=origin[c][0],oy=origin[c][1],oz=origin[c][2];
      const int g=c*RN+(((ox+x)&31)*32+((oy+y)&31))*34+((oz+z)&31);
      tile[c][(x*T+y)*S+z]=grid[g];
      if constexpr(D) tileD[c][(x*T+y)*S+z]=gridD[g];
    }
    __syncthreads();
  }
  constexpr int RANKS=PAIRED?BLOCK/2:BLOCK;
  const int cos=PAIRED?(tid&1):0;
  const int local=PAIRED?(tid/2):tid;
  for(int rank=local;rank<cstart[8];rank+=RANKS) {
    int sub=0;
#pragma unroll
    for(int k=1;k<8;k++)sub+=rank>=cstart[k];
    const int i=ccell[sub]*cv.cap+rank-cstart[sub];
    const float4 p=cv.pos[i];
    const float3 g=make_float3(p.x*gs.x,p.y*gs.y,p.z*gs.z);
    float3 f=make_float3(0,0,0), fd=make_float3(0,0,0);
#pragma unroll 1
    for(int c=cos;c<(PAIRED?cos+1:2);++c){
      const float off=.5f*c;
      float wx[P],wy[P],wz[P],dx[P],dy[P],dz[P];
      int mx,my,mz;
      if constexpr(SI){
        mx=si_weights<P,true>(g.x-off,wx,dx)-(CACHE?origin[c][0]:0);
        my=si_weights<P,true>(g.y-off,wy,dy)-(CACHE?origin[c][1]:0);
        mz=si_weights<P,true>(g.z-off,wz,dz)-(CACHE?origin[c][2]:0);
      } else {
        mx=esp_weights<P,true>(g.x-off,wx,dx)-(CACHE?origin[c][0]:0);
        my=esp_weights<P,true>(g.y-off,wy,dy)-(CACHE?origin[c][1]:0);
        mz=esp_weights<P,true>(g.z-off,wz,dz)-(CACHE?origin[c][2]:0);
      }
      for(int ix=0;ix<P;++ix){
        float tx=0,ty=0,tzz=0,ux=0,uy=0,uzz=0;
#pragma unroll
        for(int iy=0;iy<P;++iy){
          const float* q=CACHE?tile[c]+((mx+ix)*T+my+iy)*S+mz:
              grid+c*RN+(((mx+ix)&31)*32+((my+iy)&31))*34;
          float t=0,tz=0;
#pragma unroll
          for(int iz=0;iz<P;++iz){const float v=q[CACHE?iz:((mz+iz)&31)];t+=wz[iz]*v;tz+=dz[iz]*v;}
          tx+=wy[iy]*t;ty+=dy[iy]*t;tzz+=wy[iy]*tz;
          if constexpr(D && CACHE) {
            const float* qd=tileD[c]+((mx+ix)*T+my+iy)*S+mz;
            float u=0,uz=0;
#pragma unroll
            for(int iz=0;iz<P;++iz){const float v=qd[iz];u+=wz[iz]*v;uz+=dz[iz]*v;}
            ux+=wy[iy]*u;uy+=dy[iy]*u;uzz+=wy[iy]*uz;
          }
        }
        f.x+=dx[ix]*tx;f.y+=wx[ix]*ty;f.z+=wx[ix]*tzz;
        if constexpr(D){fd.x+=dx[ix]*ux;fd.y+=wx[ix]*uy;fd.z+=wx[ix]*uzz;}
      }
    }
    if constexpr(PAIRED){
      const unsigned mask=__activemask();
      f.x+=__shfl_xor_sync(mask,f.x,1);f.y+=__shfl_xor_sync(mask,f.y,1);f.z+=__shfl_xor_sync(mask,f.z,1);
      if constexpr(D){fd.x+=__shfl_xor_sync(mask,fd.x,1);fd.y+=__shfl_xor_sync(mask,fd.y,1);fd.z+=__shfl_xor_sync(mask,fd.z,1);}
    }
    if(!PAIRED||cos==0){
      const int atom=cv.atom[i];
      const float s=factor*p.w;
      float3 out=make_float3(s*f.x,s*f.y,s*f.z);
      if constexpr(D){const float sd=factor*coef[atom];out.x+=sd*fd.x;out.y+=sd*fd.y;out.z+=sd*fd.z;}
      soa_store(force,forceN,atom,make_float3(out.x*gs.x,out.y*gs.y,out.z*gs.z));
    }
  }
}

template<int BLOCK, bool PAIRED, int P=4, bool SI=false, bool CACHE=true, bool D=false>
__global__ void __launch_bounds__(BLOCK, 512/BLOCK)
bcc_gather_kernel(CellView cv, float3 gs, const float* __restrict__ grid,
                  float factor, float3* __restrict__ force,int forceN,float3 margin,
                  const float* __restrict__ gridD=nullptr,const float* __restrict__ coef=nullptr) {
  gather_bcc_tile<BLOCK,PAIRED,P,SI,CACHE,D,10>(cv,gs,grid,factor,force,forceN,margin,gridD,coef);
}

template<int T>
__global__ void __launch_bounds__(256, 2)
bcc_gather_disp(CellView cv, float3 gs, const float* __restrict__ grid,
                float factor, float3* __restrict__ force,int forceN,float3 margin,
                const float* __restrict__ gridD,const float* __restrict__ coef) {
  gather_bcc_tile<256,true,4,true,true,true,T>(cv,gs,grid,factor,force,forceN,margin,gridD,coef);
}
