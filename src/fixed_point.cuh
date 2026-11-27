// Deterministic force accumulation: 64-bit fixed point (2^-32 resolution, range +-2^31) with integer atomics,
// whose sum does not depend on the order of the additions. Used when `deterministic` is set.
#pragma once
#include <cuda_runtime.h>

namespace acemd {

constexpr double kDetScale = 4294967296.0;  // 2^32

__device__ __forceinline__ void det_add(unsigned long long* p, float v) {
  atomicAdd(p, (unsigned long long)__double2ll_rn((double)v * kDetScale));
}

// out[i] = in[i] / 2^32 (as float); in[] is cleared for the next accumulation
__global__ inline void det_to_float_kernel(int n, unsigned long long* in, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = (float)((double)(long long)in[i] * (1.0 / kDetScale));
  in[i] = 0ull;
}

}  // namespace acemd
