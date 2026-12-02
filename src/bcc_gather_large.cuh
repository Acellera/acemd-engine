// Read one contiguous line of the mesh with each group of 16 lanes.
constexpr int kLargeBccGatherThreads=256;

template<int N>
__global__ void __launch_bounds__(kLargeBccGatherThreads,4)
bcc_gather_large_brick(CellView cv, float3 gs, float3 margin, LargeBccBrick brick,
                       const float* __restrict__ grid, float scale, float3* __restrict__ force, int stride) {
  constexpr int B=kLargeBccGatherThreads, RS=2*(N/2+1), RN=N*N*RS;
  const int tid=threadIdx.x;
  const int3 start=make_int3(blockIdx.x*brick.cells.x,blockIdx.y*brick.cells.y,blockIdx.z*brick.cells.z);
  __shared__ int prefix[65], slots[64];
  __shared__ int3 origin[2];
  extern __shared__ float tiles[];
  bcc_large_cell_prefix(cv,brick,start,prefix,slots);
  if (tid<2) origin[tid]=bcc_large_origin<N>(start,cv.nc,margin,.5f*tid);
  __syncthreads();
  const int total=prefix[brick.count];
  if (!total) return;

  const int ty=brick.extent.y, tz=brick.extent.z, rows=brick.extent.x*ty, pitch=tz|1, volume=rows*pitch;
  constexpr int rowStep=B/32;
  const int coset=tid/(B/2), z=tid&15;
  if (z<tz) {
    const int3 o=origin[coset];
    const int gz=wrap_bcc_index<N>(o.z+z), first=tid%(B/2)/16;
    int x=first>=ty, y=first-x*ty;
    for (int row=first;row<rows;row+=rowStep) {
      const int g=(wrap_bcc_index<N>(o.x+x)*N+wrap_bcc_index<N>(o.y+y))*RS+gz;
      tiles[coset*volume+row*pitch+z]=grid[coset*RN+g];
      // The extent is at least five, so a row advance has at most two carries.
      y+=rowStep;
      const int carry=y>=ty;
      x+=carry; y-=carry*ty;
      const int carry2=y>=ty;
      x+=carry2; y-=carry2*ty;
    }
  }
  __syncthreads();

  for (int rank=tid;rank<total;rank+=B) {
    const int slot=bcc_large_slot(rank,brick.count,prefix,slots);
    const float4 p=cv.pos[slot];
    const float3 g=make_float3(p.x*gs.x,p.y*gs.y,p.z*gs.z);
    float3 f{};
#pragma unroll 1
    for (int c=0;c<2;++c) {
      const int3 o=origin[c];
      const float off=.5f*c;
      float wx[4],wy[4],wz[4],dx[4],dy[4],dz[4];
      const int mx=si_weights<4,true>(g.x-off,wx,dx)-o.x;
      const int my=si_weights<4,true>(g.y-off,wy,dy)-o.y;
      const int mz=si_weights<4,true>(g.z-off,wz,dz)-o.z;
      const float* q0=tiles+c*volume+(mx*ty+my)*pitch+mz;
      float3 sum{};
      for (int ix=0;ix<4;++ix) {
        float sx=0,sy=0,sz=0;
#pragma unroll
        for (int iy=0;iy<4;++iy) {
          const float* q=q0+(ix*ty+iy)*pitch;
          float v=0,dv=0;
#pragma unroll
          for (int iz=0;iz<4;++iz) {
            v+=wz[iz]*q[iz]; dv+=dz[iz]*q[iz];
          }
          sx+=wy[iy]*v; sy+=dy[iy]*v; sz+=wy[iy]*dv;
        }
        sum.x+=dx[ix]*sx; sum.y+=wx[ix]*sy; sum.z+=wx[ix]*sz;
      }
      f.x+=sum.x; f.y+=sum.y; f.z+=sum.z;
    }
    const float s=scale*p.w;
    soa_store(force,stride,cv.atom[slot],make_float3(s*f.x*gs.x,s*f.y*gs.y,s*f.z*gs.z));
  }
}
