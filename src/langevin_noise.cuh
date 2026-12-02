#pragma once
#include <curand_kernel.h>

namespace acemd {

__device__ __forceinline__ float3 langevin_noise(int atom, unsigned long long step, unsigned long long seed) {
  // Only one aligned Philox block is consumed per atom and step. Use the library's
  // Philox primitive directly to avoid constructing and immediately advancing a state.
  // The 2^66-value subsequence for each atom and the seed match curand_init, and
  // step*4 (unsigned wrap) is the offset used by curand_normal4.
  const uint4 c = make_uint4((unsigned int)step, (unsigned int)((step >> 32) & 0x3fffffffULL), (unsigned int)atom, 0);
  const uint2 k = make_uint2((unsigned int)seed, (unsigned int)(seed >> 32));
  const uint4 v = curand_Philox4x32_10(c, k);
  const float2 xy = _curand_box_muller(v.x, v.y), zw = _curand_box_muller(v.z, v.w);
  return make_float3(xy.x, xy.y, zw.x);
}

}  // namespace acemd
