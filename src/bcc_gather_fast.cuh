// Fixed 32-cubed exact-moment gather with independently sized brick axes.
// As in the original gather, only the loads and force addresses depend on the
// brick layout. The SI4 adjoint keeps its original order of operations.
struct GatherTile {
  int3 extent;
  int pitch, rows;
};

template<int BX, int BY, int BZ>
__global__ void __launch_bounds__(256, 4)
bcc_gather_fast(CellView cv, float3 gs, float3 margin, GatherTile shape,
                const float* __restrict__ grid, float scale, float3* __restrict__ force, int stride) {
  constexpr int block=256, cells=BX*BY*BZ, cosetStride=32*32*34;
  constexpr unsigned cellMask=(1u<<cells)-1;
  __shared__ int start[cells+1], base[cells];
  __shared__ int3 origin[2];
  extern __shared__ float tiles[];
  const int tid=threadIdx.x;
  const int bx=blockIdx.x*BX, by=blockIdx.y*BY, bz=blockIdx.z*BZ;
  if (tid<cells) {
    const int x=bx+tid%BX, y=by+(tid/BX)%BY, z=bz+tid/(BX*BY);
    const bool live=x<cv.nc.x && y<cv.nc.y && z<cv.nc.z;
    const int cell=live ? x+cv.nc.x*(y+cv.nc.y*z) : 0;
    const int n=live ? min(cv.count[cell],cv.cap) : 0;
    int total=n;
#pragma unroll
    for (int d=1;d<cells;d*=2) {
      const int before=__shfl_up_sync(cellMask,total,d);
      if (tid>=d) total+=before;
    }
    start[tid]=total-n;
    if (tid==cells-1) start[cells]=total;
    base[tid]=cell*cv.cap;
  }
  if (tid<2) {
    const float shift=.5f*tid;
    origin[tid]=make_int3(__float2int_ru(float(bx)*32/cv.nc.x-2.f-margin.x-shift),
                          __float2int_ru(float(by)*32/cv.nc.y-2.f-margin.y-shift),
                          __float2int_ru(float(bz)*32/cv.nc.z-2.f-margin.z-shift));
  }
  __syncthreads();

  const int ty=shape.extent.y,tz=shape.extent.z,pitch=shape.pitch,volume=shape.rows*pitch;
  // Each group of 16 lanes reads a contiguous row. Carry into x when
  // advancing the row so the load loop needs no integer division.
  constexpr int rowStep=block/32;
  const int coset=tid/(block/2), z=tid&15;
  if (z<tz) {
    const int3 o=origin[coset];
    const int gz=(o.z+z)&31;
    const int first=tid%(block/2)/16;
    int x=first>=ty, y=first-x*ty;
    for (int r=first;r<shape.rows;r+=rowStep) {
      const int address=((((o.x+x)&31)*32)+((o.y+y)&31))*34+gz;
      tiles[coset*volume+r*pitch+z]=grid[coset*cosetStride+address];
      y+=rowStep;
      const int carry=y>=ty;
      x+=carry; y-=carry*ty;
      const int carry2=y>=ty;
      x+=carry2; y-=carry2*ty;
    }
  }
  __syncthreads();

  for (int rank=tid;rank<start[cells];rank+=block) {
    int sub=0;
#pragma unroll
    for (int k=1;k<cells;++k) sub+=rank>=start[k];
    const int i=base[sub]+rank-start[sub];
    const float4 p=cv.pos[i];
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
      for (int ix=0;ix<4;++ix) {
        float tx=0,tyf=0,tzz=0;
#pragma unroll
        for (int iy=0;iy<4;++iy) {
          const float* q=q0+(ix*ty+iy)*pitch;
          float t=0,tz=0;
#pragma unroll
          for (int iz=0;iz<4;++iz) {
            const float v=q[iz];
            t+=wz[iz]*v; tz+=dz[iz]*v;
          }
          tx+=wy[iy]*t; tyf+=dy[iy]*t; tzz+=wy[iy]*tz;
        }
        f.x+=dx[ix]*tx; f.y+=wx[ix]*tyf; f.z+=wx[ix]*tzz;
      }
    }
    const float s=scale*p.w;
    soa_store(force,stride,cv.atom[i],make_float3(s*f.x*gs.x,s*f.y*gs.y,s*f.z*gs.z));
  }
}

struct GatherCandidate {
  dim3 grid;
  GatherTile tile;
  const void* kernel;
  int3 brick;

  size_t shared_bytes() const { return 2u*tile.rows*tile.pitch*sizeof(float); }
};

static GatherTile gather_tile(int3 t) {
  return {t,t.z|1,t.x*t.y};
}

template<int BX, int BY, int BZ>
static void add_gather_candidate(std::vector<GatherCandidate>& plans, const CellView& cv, float3 margin) {
  const int3 tile=make_int3(gather_extent(cv.nc.x,BX,margin.x),gather_extent(cv.nc.y,BY,margin.y),
                           gather_extent(cv.nc.z,BZ,margin.z));
  // One group of 16 lanes loads each contiguous row.
  if (std::max({tile.x,tile.y,tile.z})>16) return;
  const dim3 grid((cv.nc.x+BX-1)/BX,(cv.nc.y+BY-1)/BY,(cv.nc.z+BZ-1)/BZ);
  plans.push_back({grid,gather_tile(tile),reinterpret_cast<const void*>(bcc_gather_fast<BX,BY,BZ>),
                   make_int3(BX,BY,BZ)});
}

// Estimate work on the busiest SM from tile reads and adjoint work.
// Use a nominal population for capacity comparison. The actual work
// in a brick comes from its cell counts at each step.
static double gather_cost(const GatherCandidate& p, int sms, int capacity) {
  constexpr int atomsPerCell=20, block=256, warps=block/32;
  const int bricks=p.grid.x*p.grid.y*p.grid.z;
  const int waves=(bricks+sms*capacity-1)/(sms*capacity);
  const int busiest=(bricks+sms-1)/sms;
  const int resident=std::min(busiest,capacity);
  const int atoms=atomsPerCell*p.brick.x*p.brick.y*p.brick.z;
  const int groups=(atoms+block-1)/block;
  const double tileWork=double(2*p.tile.rows*p.tile.extent.z)*busiest/std::min(warps*resident,16);
  const double adjointWork=double(atoms)*busiest/std::min(32*resident,256);
  return tileWork+25*adjointWork+8*waves*groups;
}
