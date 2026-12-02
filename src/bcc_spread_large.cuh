// Rectangular shared tiles. Keep the integer deposit and its rounding order.
constexpr int kLargeBccSpreadThreads=128;

__device__ __forceinline__ void bcc_large_deposit(float4 p, float3 gs, int3 origin, float off,
                                                  int ty, int tz, int* tile) {
  float wx[4],wy[4],wz[4];
  const int mx=si_weights<4,false>(p.x*gs.x-off,wx,nullptr)-origin.x;
  const int my=si_weights<4,false>(p.y*gs.y-off,wy,nullptr)-origin.y;
  const int mz=si_weights<4,false>(p.z*gs.z-off,wz,nullptr)-origin.z;
  const int plane=ty*tz;
  int* root=tile+mx*plane+my*tz+mz;
  const float charge=p.w*kGridFix;
#pragma unroll
  for (int x=0;x<4;++x) {
    const float qx=wx[x]*charge;
#pragma unroll
    for (int y=0;y<4;++y) {
      const float qxy=qx*wy[y];
#pragma unroll
      for (int z=0;z<4;++z) atomicAdd(root+x*plane+y*tz+z,__float2int_rn(qxy*wz[z]));
    }
  }
}

template<int N, int Guard>
__global__ void __launch_bounds__(kLargeBccSpreadThreads)
bcc_spread_large_brick(CellView cv, float3 gs, float3 margin, float* grid, const int* rebuild,
                       LargeBccBrick brick, int reciprocalTileY, int safeAtoms) {
  if constexpr (Guard!=0) if (bool(*rebuild)!=(Guard>0)) return;
  constexpr int B=kLargeBccSpreadThreads, RS=2*(N/2+1), RN=N*N*RS;
  const int tid=threadIdx.x, coset=blockIdx.x&1;
  const int3 start=make_int3((blockIdx.x>>1)*brick.cells.x,blockIdx.y*brick.cells.y,blockIdx.z*brick.cells.z);
  __shared__ int prefix[65], slots[64];
  __shared__ int3 origin;
  extern __shared__ long long scratch[];
  const int ty=brick.extent.y, tz=brick.extent.z, volume=brick.extent.x*ty*tz;
  const bool mayChunk=safeAtoms<brick.count*cv.cap;
  int* tile=reinterpret_cast<int*>(scratch+(mayChunk ? volume : 0));
  const float off=.5f*coset;
  if (!tid) origin=bcc_large_origin<N>(start,cv.nc,margin,off);
  bcc_large_cell_prefix(cv,brick,start,prefix,slots);
  for (int i=tid;i<volume;i+=B) tile[i]=0;
  __syncthreads();
  const int total=prefix[brick.count];
  if (!total) return;
  const bool chunk=total>safeAtoms;
  // Merge chunk sums as integers, then round the brick once at the grid.
  for (int begin=0;begin<total;begin+=safeAtoms) {
    const int end=min(total,begin+safeAtoms);
    for (int rank=begin+tid;rank<end;rank+=B)
      bcc_large_deposit(cv.pos[bcc_large_slot(rank,brick.count,prefix,slots)],gs,origin,off,ty,tz,tile);
    __syncthreads();
    if (chunk) {
      for (int i=tid;i<volume;i+=B) {
        scratch[i]=(begin ? scratch[i] : 0LL)+tile[i];
        tile[i]=0;
      }
      if (end<total) __syncthreads();
    }
  }
  for (int i=tid;i<volume;i+=B) {
    const float val=chunk ? __ll2float_rn(scratch[i]) : __int2float_rn(tile[i]);
    if (!val) continue;
    const int row=bcc_brick_div(i,tz,brick.reciprocalZ);
    const int x=bcc_brick_div(row,ty,reciprocalTileY);
    const int y=row-x*ty, z=i-row*tz;
    const int g=(wrap_bcc_index<N>(origin.x+x)*N+wrap_bcc_index<N>(origin.y+y))*RS+
                wrap_bcc_index<N>(origin.z+z);
    atomicAdd(grid+coset*RN+g,val*kInvGridFix);
  }
}
