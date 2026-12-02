// The rectangular kernels use the same moment-exact P4 window and fixed-point
// scatter as the 32-cubed path. They share the mapping from a brick rank to a
// cell slot. This file is included in pme.cu after the assignment helpers.
struct BccBrick {
  int starts[9], cells[8];

  __device__ void load(CellView cv, int3 b) {
    const int lane=threadIdx.x;
    if (lane>=8) return;
    const int x=2*b.x+(lane&1), y=2*b.y+((lane>>1)&1), z=2*b.z+(lane>>2);
    const bool valid=x<cv.nc.x && y<cv.nc.y && z<cv.nc.z;
    const int cell=valid ? x+cv.nc.x*(y+cv.nc.y*z) : 0;
    const int count=valid ? min(cv.count[cell],cv.cap) : 0;
    int sum=count;
#pragma unroll
    for (int d=1;d<8;d*=2) {
      const int prev=__shfl_up_sync(0xff,sum,d,8);
      if (lane>=d) sum+=prev;
    }
    cells[lane]=cell*cv.cap;
    starts[lane]=sum-count;
    if (lane==7) starts[8]=sum;
  }

  __device__ int slot(int rank) const {
    int cell=0;
#pragma unroll
    for (int i=1;i<8;++i) cell+=rank>=starts[i];
    return cells[cell]+rank-starts[cell];
  }
};

__device__ int3 bcc_brick_coords(CellView cv, int brick) {
  const int nx=(cv.nc.x+1)/2, ny=(cv.nc.y+1)/2;
  return make_int3(brick%nx,(brick/nx)%ny,brick/(nx*ny));
}

__device__ int3 bcc_tile_origin(int3 brick, CellView cv, int3 grid, float3 margin, float offset) {
  return make_int3(__float2int_ru(float(2*brick.x)*grid.x/cv.nc.x-2.f-offset-margin.x),
                   __float2int_ru(float(2*brick.y)*grid.y/cv.nc.y-2.f-offset-margin.y),
                   __float2int_ru(float(2*brick.z)*grid.z/cv.nc.z-2.f-offset-margin.z));
}

__device__ __forceinline__ int wrap_one_image(int i, int n) {
  return i<0 ? i+n : i>=n ? i-n : i;
}

__device__ __forceinline__ int bcc_tile_point(int3 origin, int3 grid, int stride, int x, int y, int z) {
  return (wrap_one_image(origin.x+x,grid.x)*grid.y+wrap_one_image(origin.y+y,grid.y))*stride+
          wrap_one_image(origin.z+z,grid.z);
}

template<int Tile>
__global__ void __launch_bounds__(128)
bcc_spread_rectangular(CellView cv, float3 gs, float3 margin, int3 grid, int stride, float* mesh) {
  constexpr int block=128, points=Tile*Tile*Tile;
  __shared__ BccBrick atoms;
  __shared__ int tile[points];
  const int lane=threadIdx.x, coset=blockIdx.x&1;
  const auto brick=bcc_brick_coords(cv,blockIdx.x>>1);
  atoms.load(cv,brick);
  for (int k=lane;k<points;k+=block) tile[k]=0;
  __syncthreads();

  const float offset=.5f*coset;
  const auto origin=bcc_tile_origin(brick,cv,grid,margin,offset);
  for (int rank=lane;rank<atoms.starts[8];rank+=block) {
    const float4 p=cv.pos[atoms.slot(rank)];
    float x[4],y[4],z[4];
    const int mx=si_weights<4,false>(p.x*gs.x-offset,x,nullptr)-origin.x;
    const int my=si_weights<4,false>(p.y*gs.y-offset,y,nullptr)-origin.y;
    const int mz=si_weights<4,false>(p.z*gs.z-offset,z,nullptr)-origin.z;
    const float charge=p.w*kGridFix;
#pragma unroll
    for (int ix=0;ix<4;++ix) {
      const float qx=x[ix]*charge;
#pragma unroll
      for (int iy=0;iy<4;++iy) {
        const float qxy=qx*y[iy];
        int* row=tile+((mx+ix)*Tile+my+iy)*Tile+mz;
#pragma unroll
        for (int iz=0;iz<4;++iz) atomicAdd(row+iz,__float2int_rn(qxy*z[iz]));
      }
    }
  }
  __syncthreads();
  mesh+=coset*grid.x*grid.y*stride;
  for (int k=lane;k<points;k+=block) {
    const int value=tile[k];
    if (value) atomicAdd(mesh+bcc_tile_point(origin,grid,stride,k/(Tile*Tile),k/Tile%Tile,k%Tile),
                         value*kInvGridFix);
  }
}

template<int Tile>
__global__ void __launch_bounds__(256,2)
bcc_gather_rectangular(CellView cv, float3 gs, float3 margin, int3 grid, int stride,
                       const float* __restrict__ mesh, float factor, float3* __restrict__ force, int forceN) {
  constexpr bool cached=Tile>0;
  constexpr int block=256, pitch=Tile+1, points=Tile*Tile*Tile;
  __shared__ BccBrick atoms;
  __shared__ float tile[cached ? 2 : 1][cached ? Tile*Tile*pitch : 1];
  __shared__ int3 origin[2];
  const int lane=threadIdx.x, coset=lane&1, cosetStride=grid.x*grid.y*stride;
  const auto brick=bcc_brick_coords(cv,blockIdx.x);
  atoms.load(cv,brick);
  if constexpr (cached) {
    if (lane<2) origin[lane]=bcc_tile_origin(brick,cv,grid,margin,.5f*lane);
  }
  __syncthreads();
  if constexpr (cached) {
    for (int k=lane;k<2*points;k+=block) {
      const int c=k/points, t=k%points;
      const int x=t/(Tile*Tile), y=t/Tile%Tile, z=t%Tile;
      tile[c][(x*Tile+y)*pitch+z]=mesh[c*cosetStride+bcc_tile_point(origin[c],grid,stride,x,y,z)];
    }
    __syncthreads();
  }

  const float offset=.5f*coset;
  const auto base=cached ? origin[coset] : make_int3(0,0,0);
  mesh+=coset*cosetStride;
  for (int rank=lane/2;rank<atoms.starts[8];rank+=block/2) {
    const int slot=atoms.slot(rank);
    const float4 p=cv.pos[slot];
    float wx[4],wy[4],wz[4],dx[4],dy[4],dz[4];
    const int mx=si_weights<4,true>(p.x*gs.x-offset,wx,dx)-base.x;
    const int my=si_weights<4,true>(p.y*gs.y-offset,wy,dy)-base.y;
    const int mz=si_weights<4,true>(p.z*gs.z-offset,wz,dz)-base.z;
    float3 f{};
    for (int ix=0;ix<4;++ix) {
      float tx=0,ty=0,tzz=0;
#pragma unroll
      for (int iy=0;iy<4;++iy) {
        const float* row=cached ? tile[coset]+((mx+ix)*Tile+my+iy)*pitch+mz
            : mesh+(wrap_index(mx+ix,grid.x)*grid.y+wrap_index(my+iy,grid.y))*stride;
        float t=0,tz=0;
#pragma unroll
        for (int iz=0;iz<4;++iz) {
          const float v=row[cached ? iz : wrap_index(mz+iz,grid.z)];
          t+=wz[iz]*v;
          tz+=dz[iz]*v;
        }
        tx+=wy[iy]*t;
        ty+=dy[iy]*t;
        tzz+=wy[iy]*tz;
      }
      f.x+=dx[ix]*tx;
      f.y+=wx[ix]*ty;
      f.z+=wx[ix]*tzz;
    }
    const unsigned mask=__activemask();
    f.x+=__shfl_xor_sync(mask,f.x,1);
    f.y+=__shfl_xor_sync(mask,f.y,1);
    f.z+=__shfl_xor_sync(mask,f.z,1);
    if (!coset) {
      const float scale=factor*p.w;
      soa_store(force,forceN,cv.atom[slot],make_float3((scale*f.x)*gs.x,(scale*f.y)*gs.y,(scale*f.z)*gs.z));
    }
  }
}

// A tile smaller than each axis spans at most one periodic image on
// either side. The generic kernels are available for larger tiles.
template<class Launch>
bool launch_rectangular_tile(int extent, int3 grid, Launch launch) {
  const int tile=std::max(extent,8);
  if (tile>=std::min({grid.x,grid.y,grid.z})) return false;
  switch (tile) {
    case 8: launch(std::integral_constant<int,8>{}); break;
    case 9: launch(std::integral_constant<int,9>{}); break;
    case 10: launch(std::integral_constant<int,10>{}); break;
    case 11: launch(std::integral_constant<int,11>{}); break;
    case 12: launch(std::integral_constant<int,12>{}); break;
    default: return false;
  }
  return true;
}

struct RectangularCells {
  int starts[65], slots[64];

  __device__ __forceinline__ void load(CellView cv, int3 first, int3 cells) {
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    const int size = cells.x * cells.y * cells.z;
    // The numerator is at most 63 and the cell edge is in [1,4].
    const auto quotient = [](int i, int d) { return d == 3 ? (86 * i) >> 8 : i >> (d >> 1); };
    const auto count = [&](int i) {
      if (i >= size) return 0;
      const int yz = quotient(i, cells.x), z = quotient(yz, cells.y);
      const int x = first.x + i - yz * cells.x, y = first.y + yz - z * cells.y;
      if (x >= cv.nc.x || y >= cv.nc.y || first.z + z >= cv.nc.z) return 0;
      const int cell = x + cv.nc.x * (y + cv.nc.y * (first.z + z));
      slots[i] = cell * cv.cap;
      return min(cv.count[cell], cv.cap);
    };
    const int left = count(lane), right = count(lane + 32);
    int a = left, b = right;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, a, step), y = __shfl_up_sync(0xffffffffu, b, step);
      if (lane >= step) { a += x; b += y; }
    }
    const int firstTotal = __shfl_sync(0xffffffffu, a, 31);
    starts[lane] = a - left;
    starts[lane + 32] = firstTotal + b - right;
    if (lane == 31) starts[64] = firstTotal + b;
  }

  __device__ __forceinline__ int slot(int rank) const {
    int cell = 0;
#pragma unroll
    for (int step = 32; step; step /= 2) cell += starts[cell + step] <= rank ? step : 0;
    return slots[cell] + rank - starts[cell];
  }
};

__device__ __forceinline__ int3 rectangular_origin(int3 first, int3 nc, int3 grid, float3 margin, float offset) {
  return make_int3(__float2int_ru(float(first.x) * grid.x / nc.x - 2.f - offset - margin.x),
                   __float2int_ru(float(first.y) * grid.y / nc.y - 2.f - offset - margin.y),
                   __float2int_ru(float(first.z) * grid.z / nc.z - 2.f - offset - margin.z));
}

__device__ __forceinline__ int3 rectangular_wrap(int3 origin, int3 grid) {
  return make_int3(wrap_one_image(origin.x, grid.x), wrap_one_image(origin.y, grid.y), wrap_one_image(origin.z, grid.z));
}

__device__ __forceinline__ int rectangular_point(int3 origin, int3 grid, int pitch, int x, int y, int z) {
  x += origin.x; y += origin.y; z += origin.z;
  x -= x >= grid.x ? grid.x : 0;
  y -= y >= grid.y ? grid.y : 0;
  z -= z >= grid.z ? grid.z : 0;
  return (x * grid.y + y) * pitch + z;
}

constexpr int kRectangularSpreadThreads = 128;

__global__ void __launch_bounds__(kRectangularSpreadThreads)
bcc_spread_rectangular_adaptive(CellView cv, float3 gs, float3 margin, int3 grid, int pitch,
                                 RectangularBccBrick brick, int safeAtoms, float* mesh) {
  constexpr int Block = kRectangularSpreadThreads;
  const int tid = threadIdx.x, coset = blockIdx.x & 1;
  const int3 first = make_int3((blockIdx.x >> 1) * brick.cells.x, blockIdx.y * brick.cells.y,
                               blockIdx.z * brick.cells.z);
  __shared__ RectangularCells atoms;
  __shared__ int3 origin, wrapped;
  extern __shared__ int sums[];
  const float offset = .5f * coset;
  if (!tid) {
    origin = rectangular_origin(first, cv.nc, grid, margin, offset);
    wrapped = rectangular_wrap(origin, grid);
  }
  atoms.load(cv, first, brick.cells);
  __syncthreads();
  mesh += coset * grid.x * grid.y * pitch;
  const int total = atoms.starts[64];
  for (int begin = 0; begin < total;) {
    const int end = begin + min(total - begin, safeAtoms);
    for (int i = tid; i < brick.points; i += Block) sums[i] = 0;
    __syncthreads();
    for (int rank = begin + tid; rank < end; rank += Block) {
      const float4 p = cv.pos[atoms.slot(rank)];
      float wx[4], wy[4], wz[4];
      const int x = si_weights<4,false>(p.x * gs.x - offset, wx, nullptr) - origin.x;
      const int y = si_weights<4,false>(p.y * gs.y - offset, wy, nullptr) - origin.y;
      const int z = si_weights<4,false>(p.z * gs.z - offset, wz, nullptr) - origin.z;
      const float q = p.w * kGridFix;
#pragma unroll
      for (int ix = 0; ix < 4; ++ix) {
        const float qx = wx[ix] * q;
#pragma unroll
        for (int iy = 0; iy < 4; ++iy) {
          const float qxy = qx * wy[iy];
          int* row = sums + ((x + ix) * brick.tile.y + y + iy) * brick.pitch + z;
#pragma unroll
          for (int iz = 0; iz < 4; ++iz) atomicAdd(row + iz, __float2int_rn(qxy * wz[iz]));
        }
      }
    }
    __syncthreads();
    for (int i = tid; i < brick.points; i += Block) {
      const int value = sums[i];
      if (!value) continue;
      // For a numerator below 65536 these reciprocals overshoot by at most one.
      int row = (i * brick.reciprocalZ) >> 16;
      row -= row * brick.pitch > i;
      int x = (row * brick.reciprocalY) >> 16;
      x -= x * brick.tile.y > row;
      const int y = row - x * brick.tile.y, z = i - row * brick.pitch;
      const int g = rectangular_point(wrapped, grid, pitch, x, y, z);
      atomicAdd(mesh + g, value * kInvGridFix);
    }
    begin = end;
    if (begin < total) __syncthreads();
  }
}

constexpr int kRectangularGatherThreads = 128;

__global__ void __launch_bounds__(kRectangularGatherThreads, 8)
bcc_gather_rectangular_rows(CellView cv, float3 gs, float3 margin, int3 grid, int pitch,
                            RectangularBccBrick brick, const float* __restrict__ mesh, float factor,
                            float3* __restrict__ force, int forceN) {
  constexpr int Block = kRectangularGatherThreads;
  const int tid = threadIdx.x, cosetSize = grid.x * grid.y * pitch;
  const int3 first = make_int3(blockIdx.x * brick.cells.x, blockIdx.y * brick.cells.y, blockIdx.z * brick.cells.z);
  __shared__ RectangularCells atoms;
  __shared__ int3 origin[2], wrapped[2];
  extern __shared__ float tiles[];
  if (tid < 2) {
    origin[tid] = rectangular_origin(first, cv.nc, grid, margin, .5f * tid);
    wrapped[tid] = rectangular_wrap(origin[tid], grid);
  }
  atoms.load(cv, first, brick.cells);
  __syncthreads();
  if (!atoms.starts[64]) return;
  // One group of 16 lanes loads a row. Carry advances the row without division.
  constexpr int rowStep = Block / 32;
  const int z = tid & 15, plane = (tid >> 4) & 1;
  if (z < brick.tile.z) {
    const int start = tid >> 5, height = brick.tile.y;
    int x = start >= height, y = start - x * height;
    for (int row = start; row < brick.tile.x * height; row += rowStep) {
      tiles[plane * brick.points + row * brick.pitch + z] =
          mesh[plane * cosetSize + rectangular_point(wrapped[plane], grid, pitch, x, y, z)];
      y += rowStep;
      int carry = y >= height;
      x += carry; y -= carry * height;
      if constexpr (rowStep > 4) {
        carry = y >= height;
        x += carry; y -= carry * height;
      }
    }
  }
  __syncthreads();
  for (int rank = tid; rank < atoms.starts[64]; rank += Block) {
    const int slot = atoms.slot(rank);
    const float4 p = cv.pos[slot];
    float3 f{};
#pragma unroll 1
    for (int c = 0; c < 2; ++c) {
      float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
      const float offset = .5f * c;
      const int mx = si_weights<4,true>(p.x * gs.x - offset, wx, dx) - origin[c].x;
      const int my = si_weights<4,true>(p.y * gs.y - offset, wy, dy) - origin[c].y;
      const int mz = si_weights<4,true>(p.z * gs.z - offset, wz, dz) - origin[c].z;
      const float* root = tiles + c * brick.points + (mx * brick.tile.y + my) * brick.pitch + mz;
      float3 sum{};
      for (int ix = 0; ix < 4; ++ix) {
        float tx = 0, ty = 0, tz = 0;
#pragma unroll
        for (int iy = 0; iy < 4; ++iy) {
          const float* row = root + (ix * brick.tile.y + iy) * brick.pitch;
          float t = 0, df = 0;
#pragma unroll
          for (int iz = 0; iz < 4; ++iz) { t += wz[iz] * row[iz]; df += dz[iz] * row[iz]; }
          tx += wy[iy] * t; ty += dy[iy] * t; tz += wy[iy] * df;
        }
        sum.x += dx[ix] * tx; sum.y += wx[ix] * ty; sum.z += wx[ix] * tz;
      }
      f.x += sum.x; f.y += sum.y; f.z += sum.z;
    }
    const float q = factor * p.w;
    soa_store(force, forceN, cv.atom[slot], make_float3((q * f.x) * gs.x, (q * f.y) * gs.y, (q * f.z) * gs.z));
  }
}
