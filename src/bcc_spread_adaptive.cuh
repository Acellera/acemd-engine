// Included by pme.cu after si_weights and the fixed-point scale.
constexpr int kBccSpreadBrickThreads=128;

struct BccSpreadBrick {
  int3 cells, tile;
  int volume, reciprocalY, reciprocalZ;
};

__device__ __forceinline__ void bcc_brick_deposit(float4 p,float3 gs,int3 origin,float off,
                                                  const BccSpreadBrick& brick,int* tile) {
  float wx[4],wy[4],wz[4];
  const int mx=si_weights<4,false>(p.x*gs.x-off,wx,nullptr)-origin.x;
  const int my=si_weights<4,false>(p.y*gs.y-off,wy,nullptr)-origin.y;
  const int mz=si_weights<4,false>(p.z*gs.z-off,wz,nullptr)-origin.z;
  const int tz=brick.tile.z,plane=brick.tile.y*tz;
  int* root=tile+mx*plane+my*tz+mz;
  const float charge=p.w*kGridFix;
#pragma unroll
  for(int x=0;x<4;++x) {
    const float qx=wx[x]*charge;
#pragma unroll
    for(int y=0;y<4;++y) {
      const float qxy=qx*wy[y];
#pragma unroll
      for(int z=0;z<4;++z) atomicAdd(root+x*plane+y*tz+z,__float2int_rn(qxy*wz[z]));
    }
  }
}

__device__ __forceinline__ void bcc_brick_flush(const BccSpreadBrick& brick,const int* tile,float* grid,
                                                 int3 origin) {
  const int ty=brick.tile.y,tz=brick.tile.z;
  for(int i=threadIdx.x;i<brick.volume;i+=kBccSpreadBrickThreads) {
    const int val=tile[i];
    if(!val) continue;
    // The rounded-up reciprocals can overshoot by at most one for i < 2^16.
    int row=(i*brick.reciprocalZ)>>16;
    row-=row*tz>i;
    int x=(row*brick.reciprocalY)>>16;
    x-=x*ty>row;
    const int y=row-x*ty,z=i-row*tz;
    const int g=(((origin.x+x)&31)*32+((origin.y+y)&31))*34+((origin.z+z)&31);
    atomicAdd(grid+g,val*kInvGridFix);
  }
}

template<int Guard>
__global__ void __launch_bounds__(kBccSpreadBrickThreads)
bcc_spread_brick(CellView cv,float3 gs,float3 margin,float* grid,const int* rebuild,
                 BccSpreadBrick brick,int safeAtoms) {
  if constexpr(Guard!=0) if(bool(*rebuild)!=(Guard>0)) return;
  constexpr int RN=32*32*34,B=kBccSpreadBrickThreads;
  const int tid=threadIdx.x,cos=blockIdx.x&1;
  const int bx=(blockIdx.x>>1)*brick.cells.x;
  const int by=blockIdx.y*brick.cells.y,bz=blockIdx.z*brick.cells.z;
  const int ncell=brick.cells.x*brick.cells.y*brick.cells.z;
  __shared__ int starts[65],cells[64];
  __shared__ int3 origin;
  extern __shared__ int bccBrickScratch[];
  int* tile=bccBrickScratch;
  const float off=.5f*cos;
  if(tid==0) {
    origin=make_int3(__float2int_ru(float(bx)*32/cv.nc.x-2.f-off-margin.x),
                     __float2int_ru(float(by)*32/cv.nc.y-2.f-off-margin.y),
                     __float2int_ru(float(bz)*32/cv.nc.z-2.f-off-margin.z));
  }
  // One warp builds a prefix over up to 64 cells, in two 32-cell groups.
  if(tid<32) {
    auto cell_count=[&](int i) {
      if(i>=ncell) return 0;
      const int yx=i/brick.cells.x;
      const int x=bx+i-yx*brick.cells.x,y=by+yx%brick.cells.y,z=bz+yx/brick.cells.y;
      const bool valid=x<cv.nc.x && y<cv.nc.y && z<cv.nc.z;
      const int c=valid ? x+cv.nc.x*(y+cv.nc.y*z) : 0;
      cells[i]=c*cv.cap;
      return valid ? min(cv.count[c],cv.cap) : 0;
    };
    const int n0=cell_count(tid),n1=cell_count(tid+32);
    int s0=n0,s1=n1;
#pragma unroll
    for(int d=1;d<32;d*=2) {
      const int a=__shfl_up_sync(0xffffffffu,s0,d),b=__shfl_up_sync(0xffffffffu,s1,d);
      if(tid>=d) {s0+=a;s1+=b;}
    }
    const int mid=__shfl_sync(0xffffffffu,s0,31);
    if(tid<ncell) starts[tid]=s0-n0;
    if(tid+32<ncell) starts[tid+32]=mid+s1-n1;
    if(tid==31) starts[ncell]=s0+s1;
  }
  for(int i=tid;i<brick.volume;i+=B) tile[i]=0;
  __syncthreads();
  // Split a crowded brick if its fixed-point tile could overflow.
  const int total=starts[ncell];
  for(int begin=0;begin<total;begin+=safeAtoms) {
    const int end=min(total,begin+safeAtoms);
    if(begin) {
      for(int i=tid;i<brick.volume;i+=B) tile[i]=0;
      __syncthreads();
    }
    for(int rank=begin+tid;rank<end;rank+=B) {
      int sub=0;
#pragma unroll
      for(int d=32;d;d/=2) if(sub+d<ncell && starts[sub+d]<=rank) sub+=d;
      const float4 p=cv.pos[cells[sub]+rank-starts[sub]];
      bcc_brick_deposit(p,gs,origin,off,brick,tile);
    }
    __syncthreads();
    bcc_brick_flush(brick,tile,grid+cos*RN,origin);
    if(end<total) __syncthreads();
  }
}
