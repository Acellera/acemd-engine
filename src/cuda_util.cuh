// Common CUDA helpers: error checks, RAII device buffers, PBC, fixed-point forces.
#pragma once
#include <array>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "log.hpp"

namespace acemd {

#define CUDA_CHECK(call)                                                                       \
  do {                                                                                         \
    cudaError_t err_ = (call);                                                                 \
    if (err_ != cudaSuccess)                                                                   \
      ::acemd::fail("CUDA error %s at %s:%d: %s", cudaGetErrorName(err_), __FILE__, __LINE__, \
                    cudaGetErrorString(err_));                                                 \
  } while (0)

#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

inline int blocks_for(long n, int threads) { return (int)((n + threads - 1) / threads); }

// Owning device array.
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) { resize(n); }
  explicit DeviceBuffer(const std::vector<T>& h) { upload(h); }
  ~DeviceBuffer() { release(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) { release(); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
    return *this;
  }

  void resize(size_t n) {
    if (n == n_) return;
    release();
    if (n) CUDA_CHECK(cudaMalloc(&p_, n * sizeof(T)));
    n_ = n;
  }
  // With the default stream (s == 0) the operation completes before returning: the simulation
  // runs on a non-blocking stream, which does not order itself after the legacy default stream.
  void upload(const std::vector<T>& h, cudaStream_t s = 0) {
    resize(h.size());
    if (n_) CUDA_CHECK(cudaMemcpyAsync(p_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice, s));
    if (!s) CUDA_CHECK(cudaStreamSynchronize(0));
  }
  void download(std::vector<T>& h, cudaStream_t s = 0) const {
    h.resize(n_);
    if (n_) CUDA_CHECK(cudaMemcpyAsync(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  void zero(cudaStream_t s = 0) {
    if (n_) CUDA_CHECK(cudaMemsetAsync(p_, 0, n_ * sizeof(T), s));
    if (!s) CUDA_CHECK(cudaStreamSynchronize(0));
  }
  T* data() { return p_; }
  const T* data() const { return p_; }
  size_t size() const { return n_; }

 private:
  void release() {
    if (p_) cudaFree(p_);
    p_ = nullptr;
    n_ = 0;
  }
  T* p_ = nullptr;
  size_t n_ = 0;
};

// Orthorhombic periodic box.
// Periodic box. Orthorhombic: edge lengths L. Triclinic (tri != 0): OpenMM's reduced, lower-triangular vectors
// a = (L.x, 0, 0), b = (tilt.x, L.y, 0), c = (tilt.y, tilt.z, L.z); L is then the diagonal (the volume is its product).
struct Box {
  float3 L, invL;
  float3 tilt = make_float3(0.f, 0.f, 0.f);  // (b.x, c.x, c.y)
  int tri = 0;
};
inline Box make_box(double x, double y, double z) {
  return {make_float3((float)x, (float)y, (float)z), make_float3((float)(1 / x), (float)(1 / y), (float)(1 / z))};
}
inline Box make_box(const std::array<double, 3>& d, const std::array<double, 3>& tilt) {
  Box b = make_box(d[0], d[1], d[2]);
  b.tilt = make_float3((float)tilt[0], (float)tilt[1], (float)tilt[2]);
  b.tri = tilt[0] != 0.0 || tilt[1] != 0.0 || tilt[2] != 0.0;
  return b;
}

// LangevinMiddle (BAOAB-like, OpenMM's LangevinMiddleIntegrator): v += dt F/m; x += dt/2 v;
// v = a v + sqrt((1 - a^2) kT/m) R; x += dt/2 v; constrain. on = 0: velocity Verlet half kicks.
struct MiddleParams {
  int on = 0;
  float a = 1.0f, kT = 0.0f;
  unsigned long long seed = 0;
  const unsigned long long* step = nullptr;  // random stream key (not advanced by the drift)
};

// Energy terms, accumulated in double on the device.
enum EnergyTerm { kEBond, kEAngle, kEDihedral, kEElec, kEVdw, kERecip, kEUreyBradley, kEImproper, kECmap, kNumEnergyTerms };

// Atoms in cell order (the nonbonded cell arrays): slot k = cell * cap + rank holds an atom if
// rank < count[cell]; pos is its current wrapped position with w = q * sqrt(Coulomb constant).
struct CellView {
  int nSlots, cap;
  int3 nc;  // cell grid
  float maxDisplacement; // bound relative to each atom's reference cell (skin/2)
  const int* count;
  const float4* pos;
  const int* atom;
};

// The pieces of the total force, as ACEMD accumulates them: per-atom bonded slots
// ([slot][atom]), the direct-space nonbonded force and (on PME steps) the reciprocal force.
struct ForceParts {
  int n;
  const int* slotCount;
  const float3* slots;
  const float3* nb;
  const float3* pme;  // null on steps without PME
  float4* total;      // the summed force is also stored here (used by the next step's kick)
  const int* nbSlot;  // original atom -> current cell slot
  int nbStride;      // plane spacing in the cell-indexed direct force buffer
  const float3* disp = nullptr;  // LJ-PME reciprocal dispersion force (three planes of n), or null
  const float3* ext = nullptr;   // external forces (restraints, three planes of n), or null
  int bondFirst = 0, bondCount = 0;  // occupied range when slotCount is null
};

#ifdef __CUDACC__
// Mixed precision: a position is the unevaluated sum hi + lo of two floats ("float-float", ~48-bit mantissa).
// (hi, lo) += d exactly up to the final renormalisation (Knuth two-sum, then fast two-sum).
__device__ __forceinline__ void ff_add(float& hi, float& lo, float d) {
  const float s = __fadd_rn(hi, d);
  const float bp = __fsub_rn(s, hi);
  const float err = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, bp)), __fsub_rn(d, bp));
  const float l = __fadd_rn(lo, err);
  const float h = __fadd_rn(s, l);
  lo = __fsub_rn(l, __fsub_rn(h, s));
  hi = h;
}
__device__ __forceinline__ void ff_add3(float4& hi, float4& lo, float dx, float dy, float dz) {
  ff_add(hi.x, lo.x, dx); ff_add(hi.y, lo.y, dy); ff_add(hi.z, lo.z, dz);
}
// Force piece storage: three component planes, each n floats, within an n-float3 allocation.
__device__ __forceinline__ float3 soa_load(const float3* base,int n,int a) {
  const float* p=reinterpret_cast<const float*>(base);
  return make_float3(p[a],p[n+a],p[2*n+a]);
}
__device__ __forceinline__ void soa_store(float3* base,int n,int a,float3 v) {
  float* p=reinterpret_cast<float*>(base);p[a]=v.x;p[n+a]=v.y;p[2*n+a]=v.z;
}
// Sum atom a's force pieces, store the total and return it.
template<bool Compact = false>
__device__ __forceinline__ float3 sum_force(const ForceParts& fp, int a) {
  float3 s = make_float3(0.0f, 0.0f, 0.0f);
  if constexpr (Compact) {
    const int offset = a - fp.bondFirst;
    if (unsigned(offset) < unsigned(fp.bondCount)) s = soa_load(fp.slots, fp.bondCount, offset);
  } else {
    for (int k = 0, m = fp.slotCount[a]; k < m; ++k) {
      float3 t = soa_load(fp.slots+(size_t)k*fp.n,fp.n,a);
      s.x += t.x; s.y += t.y; s.z += t.z;
    }
  }
  const int slot = fp.nbSlot[a];
  float3 t = slot >= 0 ? soa_load(fp.nb,fp.nbStride,slot) : make_float3(0.f,0.f,0.f);
  s.x += t.x; s.y += t.y; s.z += t.z;
  if (fp.pme) { t = soa_load(fp.pme,fp.n,a); s.x += t.x; s.y += t.y; s.z += t.z; }
  if (fp.disp) { t = soa_load(fp.disp,fp.n,a); s.x += t.x; s.y += t.y; s.z += t.z; }
  if (fp.ext) { t = soa_load(fp.ext,fp.n,a); s.x += t.x; s.y += t.y; s.z += t.z; }
  fp.total[a] = make_float4(s.x, s.y, s.z, 0.0f);
  return s;
}

template<bool MaybeTriclinic = true>
__device__ __forceinline__ float3 min_image(float3 d, const Box& b) {
  if (MaybeTriclinic && b.tri) {  // OpenMM's order for reduced triclinic boxes: c, then b, then a
    float s = rintf(d.z * b.invL.z);
    d.x -= s * b.tilt.y; d.y -= s * b.tilt.z; d.z -= s * b.L.z;
    s = rintf(d.y * b.invL.y);
    d.x -= s * b.tilt.x; d.y -= s * b.L.y;
    d.x -= b.L.x * rintf(d.x * b.invL.x);
    return d;
  }
  d.x -= b.L.x * rintf(d.x * b.invL.x);
  d.y -= b.L.y * rintf(d.y * b.invL.y);
  d.z -= b.L.z * rintf(d.z * b.invL.z);
  return d;
}
// Displacement of the periodic image (m.x, m.y, m.z): m.x a + m.y b + m.z c
__device__ __forceinline__ float3 image_shift(int4 m, const Box& b) {
  return make_float3(m.x * b.L.x + m.y * b.tilt.x + m.z * b.tilt.y, m.y * b.L.y + m.z * b.tilt.z, m.z * b.L.z);
}
__device__ __forceinline__ float3 sub(float4 a, float4 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float3 scale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }

// Warp-reduce a value and add it once per warp. All threads of the warp must call this.
__device__ __forceinline__ void warp_add_energy(double* e, float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0 && v != 0.0f) atomicAdd(e, (double)v);
}
#endif  // __CUDACC__

}  // namespace acemd
