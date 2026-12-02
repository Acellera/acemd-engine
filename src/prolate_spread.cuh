// Included by pme.cu after the Prolate polynomial and the fixed-point scale.

__device__ __forceinline__ int spread_atom_cell(const int* starts, int rank) {
  // Padding the prefix with the total makes all indexes valid, even for
  // a partial brick. A rank belongs to the last prefix no greater than it.
  int cell = 0;
#pragma unroll
  for (int step = 32; step; step /= 2)
    cell += starts[cell + step] <= rank ? step : 0;
  return cell;
}

template<int P>
__device__ __forceinline__ int spread_axis_weights(float g, float charge, float (&weight)[P]) {
  const int start = __float2int_ru(g - 0.5f * P);
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < P; ++k) {
    const float y = (2.0f / P) * ((float)(start + k) - g);
    weight[k] = cheb_c<kEspWin>(cWin, fminf(y * y, 1.0f));
    sum += weight[k];
  }
  const float scale = charge / sum;
#pragma unroll
  for (int k = 0; k < P; ++k) weight[k] *= scale;
  return start;
}

constexpr int kProlateSpreadThreads = 128;

template<int P>
__global__ void __launch_bounds__(kProlateSpreadThreads)
esp_spread_brick(CellView cv, float3 gs, int3 grid, int pitch, float3 margin,
                 ProlateSpreadPlan plan, int safeAtoms, float* chargeGrid) {
  constexpr int block = kProlateSpreadThreads;
  const int tid = threadIdx.x;
  const int3 first = make_int3(blockIdx.x * plan.brick.x, blockIdx.y * plan.brick.y,
                               blockIdx.z * plan.brick.z);
  __shared__ int starts[65], slots[64];
  __shared__ int3 origin, wrapped;
  extern __shared__ int prolateSpreadTile[];
  int* tile = prolateSpreadTile;
  if (tid == 0) {
    origin = make_int3(__float2int_ru(float(first.x) * grid.x / cv.nc.x - 0.5f * P - margin.x),
                       __float2int_ru(float(first.y) * grid.y / cv.nc.y - 0.5f * P - margin.y),
                       __float2int_ru(float(first.z) * grid.z / cv.nc.z - 0.5f * P - margin.z));
    wrapped = make_int3(wrap_one_image(origin.x, grid.x), wrap_one_image(origin.y, grid.y),
                        wrap_one_image(origin.z, grid.z));
  }
  if (tid < 32) {
    const int cells = plan.brick.x * plan.brick.y * plan.brick.z;
    auto count = [&](int i) {
      if (i >= cells) return 0;
      const int yz = i / plan.brick.x;
      const int z = yz / plan.brick.y;
      const int x = first.x + i - yz * plan.brick.x;
      const int y = first.y + yz - z * plan.brick.y;
      if (x >= cv.nc.x || y >= cv.nc.y || first.z + z >= cv.nc.z) return 0;
      const int home = x + cv.nc.x * (y + cv.nc.y * (first.z + z));
      slots[i] = home * cv.cap;
      return min(cv.count[home], cv.cap);
    };
    const int left = count(tid), right = count(tid + 32);
    int end0 = left, end1 = right;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, end0, step);
      const int y = __shfl_up_sync(0xffffffffu, end1, step);
      if (tid >= step) { end0 += x; end1 += y; }
    }
    const int mid = __shfl_sync(0xffffffffu, end0, 31);
    starts[tid] = end0 - left;
    starts[tid + 32] = mid + end1 - right;
    if (tid == 31) starts[64] = mid + end1;
  }
  __syncthreads();

  const int total = starts[64];
  for (int firstAtom = 0; firstAtom < total;) {
    const int lastAtom = firstAtom + min(total - firstAtom, safeAtoms);
    for (int i = tid; i < plan.points; i += block) tile[i] = 0;
    __syncthreads();
    for (int rank = firstAtom + tid; rank < lastAtom; rank += block) {
      const int cell = spread_atom_cell(starts, rank);
      const float4 p = cv.pos[slots[cell] + rank - starts[cell]];
      float wx[P], wy[P], wz[P];
      // The staged path rounds the grid coordinate before testing window
      // endpoints. Keep that rounding when all axes are known to the compiler.
      const int x = spread_axis_weights<P>(__fmul_rn(p.x, gs.x), p.w * kGridFix, wx) - origin.x;
      const int y = spread_axis_weights<P>(__fmul_rn(p.y, gs.y), 1.0f, wy) - origin.y;
      const int z = spread_axis_weights<P>(__fmul_rn(p.z, gs.z), 1.0f, wz) - origin.z;
      int* plane = tile + (x * plan.tile.y + y) * plan.zStride + z;
#pragma unroll
      for (int dx = 0; dx < P; ++dx) {
#pragma unroll
        for (int dy = 0; dy < P; ++dy) {
          const float xy = wx[dx] * wy[dy];
          int* row = plane + (dx * plan.tile.y + dy) * plan.zStride;
#pragma unroll
          for (int dz = 0; dz < P; ++dz) atomicAdd(row + dz, __float2int_rn(xy * wz[dz]));
        }
      }
    }
    __syncthreads();
    for (int i = tid; i < plan.points; i += block) {
      const int value = tile[i];
      if (!value) continue;
      // These reciprocals round up. The correction yields the exact quotient
      // for a numerator less than 65536, including for non-power-of-two grids.
      int row = (i * plan.reciprocalZ) >> 16;
      row -= row * plan.zStride > i;
      int x = (row * plan.reciprocalY) >> 16;
      x -= x * plan.tile.y > row;
      int y = row - x * plan.tile.y, z = i - row * plan.zStride;
      x += wrapped.x; y += wrapped.y; z += wrapped.z;
      if (x >= grid.x) x -= grid.x;
      if (y >= grid.y) y -= grid.y;
      if (z >= grid.z) z -= grid.z;
      atomicAdd(chargeGrid + ((size_t)x * grid.y + y) * pitch + z, value * kInvGridFix);
    }
    firstAtom = lastAtom;
    if (firstAtom < total) __syncthreads();
  }
}
