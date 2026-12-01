#include "integrator.hpp"

#include <curand_kernel.h>

#include <cmath>

#include "topology.hpp"

namespace acemd {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float3 load_force(const float4* __restrict__ f, int, int i) {
  float4 v = f[i];
  return make_float3(v.x, v.y, v.z);
}

__device__ float3 com_velocity(const float4* __restrict__ partial, int nb);

// Advance positions and the device step counter. Internal velocities retain the uniform
// translational mode; it cancels from all relative coordinates and is removed when observed.
__global__ void kick_drift_kernel(int n, float4* pos, float4* posLo, float4* posOld, float4* vel,
                                  const float4* __restrict__ f, float dt, const float4* __restrict__ partial, int nb,
                                  unsigned long long* step, int* resetFlag, MiddleParams m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) { if (!m.on) *step += 1; if (resetFlag) *resetFlag = 0; }
  if (i >= n) return;
  float4 v = vel[i], p = pos[i];
  posOld[i] = p;
  float3 F = load_force(f, n, i);
  float3 d;
  if (m.on) {  // LangevinMiddle: full kick, half drift, O step, half drift
    const float k = dt * v.w, h = 0.5f * dt;
    v.x += k * F.x; v.y += k * F.y; v.z += k * F.z;
    d = make_float3(h * v.x, h * v.y, h * v.z);
    curandStatePhilox4_32_10_t st;
    curand_init(m.seed, (unsigned long long)i, (*m.step) * 4ull, &st);
    const float4 xi = curand_normal4(&st);
    const float sig = sqrtf((1.0f - m.a * m.a) * m.kT * v.w);
    v.x = m.a * v.x + sig * xi.x; v.y = m.a * v.y + sig * xi.y; v.z = m.a * v.z + sig * xi.z;
    d.x += h * v.x; d.y += h * v.y; d.z += h * v.z;
  } else {
    float k = 0.5f * dt * v.w;
    v.x += k * F.x; v.y += k * F.y; v.z += k * F.z;
    d = make_float3(dt * v.x, dt * v.y, dt * v.z);
  }
  if (posLo) { float4 l = posLo[i]; ff_add3(p, l, d.x, d.y, d.z); posLo[i] = l; }
  else { p.x += d.x; p.y += d.y; p.z += d.z; }
  vel[i] = v;
  pos[i] = p;
}

// LangevinMiddle end of step: store the summed force for the next kick and advance the step counter
template<bool Compact>
__global__ void middle_finish_kernel(int n, ForceParts fp, unsigned long long* step) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) *step += 1;
  if (i < n) sum_force<Compact>(fp, i);
}

__device__ __forceinline__ void warp_sum_add(double* out, double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, v);
}

// Momentum for the centre-of-mass removal, without a grid-wide reduction: each block of the kick
// writes its momentum and mass to partial[block]; whoever subtracts the COM velocity (the next
// kick-drift, or subtract_com) sums the partials in every block (a few hundred float4, from L2).
// All threads of the block must call these.
__device__ void block_momentum(float px, float py, float pz, float m, float4* partial) {
  for (int o = 16; o > 0; o >>= 1) {
    px += __shfl_down_sync(0xffffffffu, px, o);
    py += __shfl_down_sync(0xffffffffu, py, o);
    pz += __shfl_down_sync(0xffffffffu, pz, o);
    m += __shfl_down_sync(0xffffffffu, m, o);
  }
  __shared__ float4 shw[kThreads / 32];
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) shw[w] = make_float4(px, py, pz, m);
  __syncthreads();
  if (threadIdx.x == 0) {
    float4 t = shw[0];
#pragma unroll
    for (int k = 1; k < kThreads / 32; ++k) { t.x += shw[k].x; t.y += shw[k].y; t.z += shw[k].z; t.w += shw[k].w; }
    partial[blockIdx.x] = t;
  }
}

// Sum of the nb partials (momentum, mass) as a velocity; zero if the partials were cleared.
__device__ float3 com_velocity(const float4* __restrict__ partial, int nb) {
  float px = 0.0f, py = 0.0f, pz = 0.0f, m = 0.0f;
  for (int k = threadIdx.x; k < nb; k += blockDim.x) {
    const float4 q = partial[k];
    px += q.x; py += q.y; pz += q.z; m += q.w;
  }
  for (int o = 16; o > 0; o >>= 1) {
    px += __shfl_down_sync(0xffffffffu, px, o);
    py += __shfl_down_sync(0xffffffffu, py, o);
    pz += __shfl_down_sync(0xffffffffu, pz, o);
    m += __shfl_down_sync(0xffffffffu, m, o);
  }
  __shared__ float4 shw[kThreads / 32];
  __shared__ float3 res;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) shw[w] = make_float4(px, py, pz, m);
  __syncthreads();
  if (threadIdx.x == 0) {
    double tx = 0, ty = 0, tz = 0, tm = 0;
    for (int k = 0; k < kThreads / 32; ++k) { tx += shw[k].x; ty += shw[k].y; tz += shw[k].z; tm += shw[k].w; }
    const double inv = tm > 0 ? 1.0 / tm : 0.0;
    res = make_float3((float)(tx * inv), (float)(ty * inv), (float)(tz * inv));
  }
  __syncthreads();
  return res;
}

// Second half kick fused with summing the force components.
template<bool Compact>
__global__ void kick_kernel(int n, float4* vel, ForceParts fp, float dt, float4* partial) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float3 F = sum_force<Compact>(fp, i);
    float4 v = vel[i];
    float k = 0.5f * dt * v.w;
    v.x += k * F.x; v.y += k * F.y; v.z += k * F.z;
    vel[i] = v;
  }
}

__global__ void momentum_kernel(int n, const float4* __restrict__ vel, float4* partial) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float px = 0.0f, py = 0.0f, pz = 0.0f, m = 0.0f;
  if (i < n) {
    float4 v = vel[i];
    if (v.w > 0.0f) { m = 1.0f / v.w; px = m * v.x; py = m * v.y; pz = m * v.z; }
  }
  block_momentum(px, py, pz, m, partial);
}

__global__ void subtract_com_kernel(int n, float4* vel, const float4* __restrict__ partial, int nb) {
  const float3 c = com_velocity(partial, nb);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || vel[i].w == 0.0f) return;
  float4 v = vel[i];
  vel[i] = make_float4(v.x - c.x, v.y - c.y, v.z - c.z, v.w);
}

__global__ void kinetic_kernel(int n, const float4* __restrict__ vel, double* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  double e = 0;
  if (i < n && vel[i].w > 0.0f) {
    float4 v = vel[i];
    e = 0.5 * ((double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z) / v.w;
  }
  warp_sum_add(out, e);
}

}  // namespace

Integrator::Integrator(int natoms, double dtAkma, double gammaPerPs, double timestepFs, double temperature,
                       uint64_t seed)
    : n_(natoms),
      dt_((float)dtAkma),
      gammaDt_((float)(gammaPerPs * timestepFs * 1e-3)),
      kT_((float)(kBoltzmann * temperature)),
      seed_(seed),
      sums_(5),
      partial_(blocks_for(natoms, kThreads)),
      step_(1) {
  step_.zero();
  sums_.zero();
  partial_.zero();
}

void Integrator::set_step(uint64_t step, cudaStream_t s) {
  unsigned long long v = step - 1;  // the next kick-drift advances it to `step`
  CUDA_CHECK(cudaMemcpyAsync(step_.data(), &v, sizeof(v), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

void Integrator::kick_drift(float4* pos, float4* posOld, float4* vel, const float4* force,
                            cudaStream_t s, int* resetFlag, float4* posLo) {
  kick_drift_kernel<<<blocks_for(n_, kThreads), kThreads, 0, s>>>(n_, pos, posLo, posOld, vel, force, dt_, partial_.data(),
                                                                 (int)partial_.size(), step_.data(), resetFlag,
                                                                 middle_params());
  CUDA_CHECK_LAUNCH();
}

MiddleParams Integrator::middle_params() const {
  MiddleParams m;
  if (!middle()) return m;
  m.on = 1;
  m.a = (float)std::exp(-(double)gammaDt_);
  m.kT = kT_;
  m.seed = seed_;
  m.step = step_.data();
  return m;
}

void Integrator::middle_finish(const ForceParts& fp, cudaStream_t s) {
  auto kernel = fp.slotCount ? middle_finish_kernel<false> : middle_finish_kernel<true>;
  kernel<<<blocks_for(n_, kThreads), kThreads, 0, s>>>(n_, fp, step_.data());
  CUDA_CHECK_LAUNCH();
}

void Integrator::kick(float4* vel, const ForceParts& fp, cudaStream_t s) {
  auto kernel = fp.slotCount ? kick_kernel<false> : kick_kernel<true>;
  kernel<<<blocks_for(n_, kThreads), kThreads, 0, s>>>(n_, vel, fp, dt_, partial_.data());
  CUDA_CHECK_LAUNCH();
}

void Integrator::remove_com_motion(float4* vel, cudaStream_t s) {
  int b = blocks_for(n_, kThreads);
  momentum_kernel<<<b, kThreads, 0, s>>>(n_, vel, partial_.data());
  subtract_com_kernel<<<b, kThreads, 0, s>>>(n_, vel, partial_.data(), (int)partial_.size());
  CUDA_CHECK_LAUNCH();
  partial_.zero(s);
}

double Integrator::kinetic_energy(const float4* vel, cudaStream_t s) {
  CUDA_CHECK(cudaMemsetAsync(sums_.data() + 4, 0, sizeof(double), s));
  kinetic_kernel<<<blocks_for(n_, kThreads), kThreads, 0, s>>>(n_, vel, sums_.data() + 4);
  CUDA_CHECK_LAUNCH();
  double ke = 0;
  CUDA_CHECK(cudaMemcpyAsync(&ke, sums_.data() + 4, sizeof(double), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return ke;
}

}  // namespace acemd
