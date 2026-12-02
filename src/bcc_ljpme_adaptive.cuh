// Included by pme.cu inside its private namespace, after si_weights.
constexpr int kLjpmeCosetSize = 32 * 32 * 34;

struct LjBrickCells {
  int starts[65], slots[64];
  int3 origins[2];
};

__device__ __forceinline__ void lj_brick_cells(CellView cv, int3 start, int3 brick, float3 margin,
                                                LjBrickCells& cells) {
  const int tid = threadIdx.x;
  if (tid < 2) {
    const float off = 0.5f * tid;
    cells.origins[tid] = make_int3(
        __float2int_ru(float(start.x) * 32 / cv.nc.x - 2.f - off - margin.x),
        __float2int_ru(float(start.y) * 32 / cv.nc.y - 2.f - off - margin.y),
        __float2int_ru(float(start.z) * 32 / cv.nc.z - 2.f - off - margin.z));
  }
  if (tid < 32) {
    const int size = brick.x * brick.y * brick.z;
    auto count = [&](int i) {
      if (i >= size) return 0;
      const int yz = i / brick.x;
      const int z = yz / brick.y;
      const int x = start.x + i - yz * brick.x;
      const int y = start.y + yz - z * brick.y;
      if (x >= cv.nc.x || y >= cv.nc.y || start.z + z >= cv.nc.z) return 0;
      const int cell = x + cv.nc.x * (y + cv.nc.y * (start.z + z));
      cells.slots[i] = cell * cv.cap;
      return min(cv.count[cell], cv.cap);
    };
    const int left = count(tid), right = count(tid + 32);
    int a = left, b = right;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, a, step);
      const int y = __shfl_up_sync(0xffffffffu, b, step);
      if (tid >= step) { a += x; b += y; }
    }
    const int first = __shfl_sync(0xffffffffu, a, 31);
    cells.starts[tid] = a - left;
    cells.starts[tid + 32] = first + b - right;
    if (tid == 31) cells.starts[64] = first + b;
  }
}

__device__ __forceinline__ int lj_brick_slot(const LjBrickCells& cells, int rank) {
  int i = 0;
#pragma unroll
  for (int step = 32; step > 0; step /= 2)
    i += cells.starts[i + step] <= rank ? step : 0;
  return cells.slots[i] + rank - cells.starts[i];
}

__device__ __forceinline__ int lj_coset_index(int3 origin, int x, int y, int z) {
  return (((origin.x + x) & 31) * 32 + ((origin.y + y) & 31)) * 34 + ((origin.z + z) & 31);
}

__device__ __forceinline__ int lj_brick_weights(float4 p, float3 gs, float off, int3 origin,
                                                 LjPmeBrick b, float (&x)[4], float (&y)[4], float (&z)[4]) {
  const int mx = si_weights<4, false>(p.x * gs.x - off, x, nullptr) - origin.x;
  const int my = si_weights<4, false>(p.y * gs.y - off, y, nullptr) - origin.y;
  const int mz = si_weights<4, false>(p.z * gs.z - off, z, nullptr) - origin.z;
  return (mx * b.tile.y + my) * b.pitch + mz;
}

__device__ __forceinline__ void lj_brick_deposit(float charge, const float (&x)[4], const float (&y)[4],
                                                 const float (&z)[4], LjPmeBrick b, int* tile) {
#pragma unroll
  for (int ix = 0; ix < 4; ++ix) {
    const float qx = x[ix] * charge;
#pragma unroll
    for (int iy = 0; iy < 4; ++iy) {
      const float qxy = qx * y[iy];
      int* row = tile + (ix * b.tile.y + iy) * b.pitch;
#pragma unroll
      for (int iz = 0; iz < 4; ++iz) atomicAdd(row + iz, __float2int_rn(qxy * z[iz]));
    }
  }
}

constexpr int kLjpmeSpreadThreads = 128;

// One block handles both fields for one brick and coset.
__global__ void __launch_bounds__(kLjpmeSpreadThreads)
bcc_spread_ljpme_adaptive(CellView cv, float3 gs, float3 margin, LjPmeBrick b, int safeAtoms,
                          const int* rebuild, int onRebuild, unsigned long long* grid,
                          unsigned long long* gridD, const float* __restrict__ coef) {
  if (rebuild && bool(*rebuild) != bool(onRebuild)) return;
  constexpr int block = kLjpmeSpreadThreads;
  const int coset = blockIdx.x & 1;
  const int3 start = make_int3((blockIdx.x >> 1) * b.cells.x, blockIdx.y * b.cells.y, blockIdx.z * b.cells.z);
  __shared__ LjBrickCells cells;
  extern __shared__ int accum[];
  lj_brick_cells(cv, start, b.cells, margin, cells);
  __syncthreads();
  const int3 origin = cells.origins[coset];
  const float off = 0.5f * coset;
  const int gridOffset = coset * kLjpmeCosetSize;
  const int total = cells.starts[64];
  for (int begin = 0; begin < total;) {
    const int end = begin + min(total - begin, safeAtoms);
    for (int i = threadIdx.x; i < 2 * b.points; i += block) accum[i] = 0;
    __syncthreads();
    for (int rank = begin + threadIdx.x; rank < end; rank += block) {
      const int slot = lj_brick_slot(cells, rank);
      const float4 p = cv.pos[slot];
      const float q = p.w * kGridFix, d = coef[cv.atom[slot]] * kGridFix;
      float x[4], y[4], z[4];
      const int offset = lj_brick_weights(p, gs, off, origin, b, x, y, z);
      lj_brick_deposit(q, x, y, z, b, accum + offset);
      if (d != 0.f) lj_brick_deposit(d, x, y, z, b, accum + b.points + offset);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < b.points; i += block) {
      int row = (i * b.reciprocalZ) >> 16;
      row -= row * b.pitch > i;
      int x = (row * b.reciprocalY) >> 16;
      x -= x * b.tile.y > row;
      const int y = row - x * b.tile.y, z = i - row * b.pitch;
      const int address = gridOffset + lj_coset_index(origin, x, y, z);
      const int q = accum[i], d = accum[b.points + i];
      // A 64-bit reduction makes the final float conversion independent of chunk size.
      if (q) atomicAdd(grid + address, static_cast<unsigned long long>(static_cast<long long>(q)));
      if (d) atomicAdd(gridD + address, static_cast<unsigned long long>(static_cast<long long>(d)));
    }
    begin = end;
    if (begin < total) __syncthreads();
  }
}

__global__ void ljpme_fixed_to_float(const unsigned long long* fixed, float* q, float* d) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 2 * kLjpmeCosetSize) return;
  q[i] = static_cast<long long>(fixed[i]) * kInvGridFix;
  d[i] = static_cast<long long>(fixed[i + 2 * kLjpmeCosetSize]) * kInvGridFix;
}

constexpr int kLjpmeGatherThreads = 128;

__global__ void __launch_bounds__(kLjpmeGatherThreads, 8)
bcc_gather_ljpme_rows(CellView cv, float3 gs, float3 margin, LjPmeBrick b,
                      const float* __restrict__ grid, const float* __restrict__ gridD,
                      const float* __restrict__ coef, float factor, float3* force, int stride) {
  constexpr int block = kLjpmeGatherThreads;
  const int tid = threadIdx.x;
  const int3 start = make_int3(blockIdx.x * b.cells.x, blockIdx.y * b.cells.y, blockIdx.z * b.cells.z);
  __shared__ LjBrickCells cells;
  extern __shared__ float tiles[];
  lj_brick_cells(cv, start, b.cells, margin, cells);
  __syncthreads();
  if (!cells.starts[64]) return;
  // Each half warp loads one contiguous Z row. Four groups service the
  // two fields and two cosets, and the rest advance rows without division.
  const int z = tid & 15, f = (tid >> 4) & 1, c = (tid >> 5) & 1;
  if (z < b.tile.z) {
    const float* field = f ? gridD : grid;
    float* dest = tiles + (2 * c + f) * b.points;
    const int3 o = cells.origins[c];
    int x = 0, y = tid >> 6;
    for (int row = y; row < b.tile.x * b.tile.y; row += block / 64) {
      dest[row * b.pitch + z] = field[c * kLjpmeCosetSize + lj_coset_index(o, x, y, z)];
      y += block / 64;
      const int carry = y >= b.tile.y;
      x += carry;
      y -= carry * b.tile.y;
    }
  }
  __syncthreads();
  for (int rank = tid; rank < cells.starts[64]; rank += block) {
    const int slot = lj_brick_slot(cells, rank);
    const float4 p = cv.pos[slot];
    const float3 g = make_float3(p.x * gs.x, p.y * gs.y, p.z * gs.z);
    float3 fq{}, fd{};
#pragma unroll 1
    for (int c = 0; c < 2; ++c) {
      const float off = 0.5f * c;
      const int3 o = cells.origins[c];
      float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
      const int x = si_weights<4, true>(g.x - off, wx, dx) - o.x;
      const int y = si_weights<4, true>(g.y - off, wy, dy) - o.y;
      const int z = si_weights<4, true>(g.z - off, wz, dz) - o.z;
      const float* base = tiles + 2 * c * b.points + (x * b.tile.y + y) * b.pitch + z;
#pragma unroll 1
      for (int ix = 0; ix < 4; ++ix) {
        float tx = 0.f, ty = 0.f, tz = 0.f, ux = 0.f, uy = 0.f, uz = 0.f;
#pragma unroll
        for (int iy = 0; iy < 4; ++iy) {
          const float* row = base + (ix * b.tile.y + iy) * b.pitch;
          float t = 0.f, td = 0.f, u = 0.f, ud = 0.f;
#pragma unroll
          for (int iz = 0; iz < 4; ++iz) {
            const float q = row[iz], d = row[b.points + iz];
            t += wz[iz] * q;
            td += dz[iz] * q;
            u += wz[iz] * d;
            ud += dz[iz] * d;
          }
          tx += wy[iy] * t; ty += dy[iy] * t; tz += wy[iy] * td;
          ux += wy[iy] * u; uy += dy[iy] * u; uz += wy[iy] * ud;
        }
        fq.x += dx[ix] * tx; fq.y += wx[ix] * ty; fq.z += wx[ix] * tz;
        fd.x += dx[ix] * ux; fd.y += wx[ix] * uy; fd.z += wx[ix] * uz;
      }
    }
    const int atom = cv.atom[slot];
    const float sq = factor * p.w, sd = factor * coef[atom];
    float3 out = make_float3(sq * fq.x, sq * fq.y, sq * fq.z);
    out.x += sd * fd.x; out.y += sd * fd.y; out.z += sd * fd.z;
    soa_store(force, stride, atom, make_float3(out.x * gs.x, out.y * gs.y, out.z * gs.z));
  }
}
