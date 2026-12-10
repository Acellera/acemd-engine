#include "disp_pme.hpp"

#include <cmath>
#include <algorithm>
#include <complex>

#include "fixed_point.cuh"

namespace acemd {
namespace {


// Cardinal B-spline weights (and derivatives) of order P at fractional offset w in [0,1) (Essmann et al.).
template <int P>
__device__ __forceinline__ void bspline(float w, float* data, float* ddata) {
  data[P - 1] = 0.f;
  data[1] = w;
  data[0] = 1.f - w;
#pragma unroll
  for (int j = 3; j < P; ++j) {
    const float div = 1.f / (j - 1);
    data[j - 1] = div * w * data[j - 2];
#pragma unroll
    for (int k = 1; k < j - 1; ++k) data[j - k - 1] = div * ((w + k) * data[j - k - 2] + (j - k - w) * data[j - k - 1]);
    data[0] = div * (1.f - w) * data[0];
  }
  ddata[0] = -data[0];
#pragma unroll
  for (int k = 1; k < P; ++k) ddata[k] = data[k - 1] - data[k];
  const float div = 1.f / (P - 1);
  data[P - 1] = div * w * data[P - 2];
#pragma unroll
  for (int k = 1; k < P - 1; ++k) data[P - k - 1] = div * ((w + k) * data[P - k - 2] + (P - k - w) * data[P - k - 1]);
  data[0] = div * (1.f - w) * data[0];
}

// Closed forms of the cardinal weights from the same recurrence.
template <int P, bool Derivative = false>
__device__ __forceinline__ void spline_values(float x, float* value, float* deriv = nullptr) {
  const float y = 1.f - x;
  const float xx = x * x, yy = y * y;
  if constexpr (P == 4) {
    value[0] = (1.f / 6) * y * yy;
    value[1] = (1.f / 6) * (4.f - (6.f - 3.f * x) * xx);
    value[2] = (1.f / 6) * (4.f - (6.f - 3.f * y) * yy);
    value[3] = (1.f / 6) * x * xx;
    if constexpr (Derivative) {
      const float middle = 0.5f + x * y;
      deriv[0] = -0.5f * yy;
      deriv[1] = 0.5f * yy - middle;
      deriv[2] = middle - 0.5f * xx;
      deriv[3] = 0.5f * xx;
    }
  } else {
    value[0] = (1.f / 24) * yy * yy;
    value[1] = (1.f / 24) * (1.f + y * (4.f + y * (6.f + y * (4.f - 4.f * y))));
    const float xy = x * y;
    value[2] = (1.f / 24) * (11.f + xy * (12.f + 6.f * xy));
    value[3] = (1.f / 24) * (1.f + x * (4.f + x * (6.f + x * (4.f - 4.f * x))));
    value[4] = (1.f / 24) * xx * xx;
    if constexpr (Derivative) {
      float lower[4];
      spline_values<4>(x, lower);
      deriv[0] = -lower[0];
      deriv[1] = lower[0] - lower[1];
      deriv[2] = lower[1] - lower[2];
      deriv[3] = lower[2] - lower[3];
      deriv[4] = lower[3];
    }
  }
}

// Fractional coordinates u = x R with OpenMM's reciprocal box R of the reduced triclinic box: diagonal invL and the
// off-diagonal terms r = (R[1][0], R[2][0], R[2][1]) (zero for orthorhombic boxes).
__device__ __forceinline__ void frac(const float4 p, float3 invL, float3 r, int3 K, int* base, float* w) {
  const float x[3] = {p.x * invL.x + p.y * r.x + p.z * r.y, p.y * invL.y + p.z * r.z, p.z * invL.z};
  const int k[3] = {K.x, K.y, K.z};
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const float u = (x[d] - floorf(x[d])) * k[d];
    const int i = min((int)u, k[d] - 1);
    base[d] = i;
    w[d] = u - i;
  }
}

template <int P>
__device__ __forceinline__ float select_weight(const float (&value)[P], int k) {
  float result = value[0];
#pragma unroll
  for (int i = 1; i < P; ++i)
    if (i == k) result = value[i];
  return result;
}

template <int P, bool Fixed>
__device__ __forceinline__ void spread_weights(const float (&f)[3], float (&tx)[P],
                                               float (&ty)[P], float (&tz)[P]) {
  if constexpr (Fixed) {
    // Preserve the weights before conversion to fixed point.
    float unused[P];
    bspline<P>(f[0], tx, unused);
    bspline<P>(f[1], ty, unused);
    bspline<P>(f[2], tz, unused);
  } else {
    spline_values<P>(f[0], tx);
    spline_values<P>(f[1], ty);
    spline_values<P>(f[2], tz);
  }
}

// One warp per active atom. Consecutive lanes cover consecutive points in
// the stencil, with its grid's contiguous axis varying fastest.
template <int P, bool Fixed>
__global__ void disp_spread_kernel(int nActive, const int* __restrict__ active, const float4* __restrict__ pos,
                                   const float* __restrict__ c, float3 invL, float3 r, int3 K, float* grid,
                                   unsigned long long* gridFixed) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= nActive) return;
  const int a = active[w];
  const float ca = c[a];
  int b[3];
  float f[3], tx[P], ty[P], tz[P];
  frac(pos[a], invL, r, K, b, f);
  spread_weights<P, Fixed>(f, tx, ty, tz);
  for (int p = lane; p < P * P * P; p += 32) {
    const int row = p / P;
    const int i = row / P, j = row % P, k = p % P;
    int x = b[0] + i, y = b[1] + j, z = b[2] + k;
    if (x >= K.x) x -= K.x;
    if (y >= K.y) y -= K.y;
    if (z >= K.z) z -= K.z;
    const size_t idx = ((size_t)x * K.y + y) * K.z + z;
    const float v = ca * select_weight(tx, i) * select_weight(ty, j) * select_weight(tz, k);
    if constexpr (Fixed) det_add(gridFixed + idx, v);
    else atomicAdd(grid + idx, v);
  }
}

// Multiply the spectrum by the influence function; energy = 1/2 sum over all m of G |Q(m)|^2.
template <bool WithEnergy>
__global__ void disp_kspace_kernel(int3 K, int nz, const float* __restrict__ G, float2* spec, double* energy) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = K.x * K.y * nz;
  double e = 0.0;
  if (idx < total) {
    const float g = G[idx];
    float2 v = spec[idx];
    if constexpr (WithEnergy) {
      const int kz = idx % nz;
      const double wgt = (kz == 0 || (K.z % 2 == 0 && kz == K.z / 2)) ? 0.5 : 1.0;  // half spectrum
      e = wgt * g * ((double)v.x * v.x + (double)v.y * v.y);
    }
    v.x *= g;
    v.y *= g;
    spec[idx] = v;
  }
  if constexpr (WithEnergy) {
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0 && e != 0.0) atomicAdd(energy, e);
  }
}

__device__ __forceinline__ int wrap_mesh_index(int k, int length) {
  return k < length ? k : k - length;
}

// Two atoms per warp. Each half warp scatters three contiguous rows of the
// y/z plane. Its first two rows also handle the other two rows of the
// stencil. Reuse these offsets and weights across all five x planes.
template <bool Fixed>
__global__ void disp_spread_planes5(int size, const int* __restrict__ active, const float4* __restrict__ pos,
                                    const float* __restrict__ coeff, float3 invL, float3 r, int3 K,
                                    float* grid, unsigned long long* gridFixed) {
  constexpr int P = 5, Rows = 3;
  const int t = blockIdx.x * blockDim.x + threadIdx.x, w = t / 16, lane = threadIdx.x % 16;
  if (w >= size || lane >= P * Rows) return;
  const int a = active[w], j = lane / P, k = lane % P;
  const float ca = coeff[a];
  int b[3];
  float f[3], tx[P], ty[P], tz[P];
  frac(pos[a], invL, r, K, b, f);
  spread_weights<P, Fixed>(f, tx, ty, tz);
  const int z = wrap_mesh_index(b[2] + k, K.z);
  const float wz = select_weight(tz, k);
  const size_t yz = (size_t)wrap_mesh_index(b[1] + j, K.y) * K.z + z;
  const float wy = select_weight(ty, j);
  const bool secondRow = j + Rows < P;
  size_t yz2 = 0;
  float wy2 = 0.f;
  if (secondRow) {
    yz2 = (size_t)wrap_mesh_index(b[1] + j + Rows, K.y) * K.z + z;
    wy2 = select_weight(ty, j + Rows);
  }
#pragma unroll
  for (int i = 0; i < P; ++i) {
    const size_t plane = (size_t)wrap_mesh_index(b[0] + i, K.x) * K.y * K.z;
    const float cx = ca * tx[i], v = (cx * wy) * wz;
    if constexpr (Fixed) det_add(gridFixed + plane + yz, v);
    else atomicAdd(grid + plane + yz, v);
    if (secondRow) {
      const float v2 = (cx * wy2) * wz;
      if constexpr (Fixed) det_add(gridFixed + plane + yz2, v2);
      else atomicAdd(grid + plane + yz2, v2);
    }
  }
}

// Contract the mesh along z, then y, then x.
template <int P, bool HoistY>
__device__ __forceinline__ void disp_gather_atom(int a, float4 pos, float c, float3 invL, float3 r, int3 K,
                                                const float* phi, float* force, int n) {
  int b[3];
  float f[3], tx[P], ty[P], tz[P], dx[P], dy[P], dz[P];
  frac(pos, invL, r, K, b, f);
  spline_values<P, true>(f[0], tx, dx);
  spline_values<P, true>(f[1], ty, dy);
  spline_values<P, true>(f[2], tz, dz);
  int z[P];
#pragma unroll
  for (int k = 0; k < P; ++k) z[k] = wrap_mesh_index(b[2] + k, K.z);
  size_t y[P];
  if constexpr (HoistY) {
#pragma unroll
    for (int j = 0; j < P; ++j) y[j] = (size_t)wrap_mesh_index(b[1] + j, K.y) * K.z;
  }
  float fx = 0.f, fy = 0.f, fz = 0.f;
#pragma unroll
  for (int i = 0; i < P; ++i) {
    const size_t plane = (size_t)wrap_mesh_index(b[0] + i, K.x) * K.y * K.z;
    float sy = 0.f, sdy = 0.f, sydz = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const float* row = phi + plane + (HoistY ? y[j] : (size_t)wrap_mesh_index(b[1] + j, K.y) * K.z);
      float sz = 0.f, sdz = 0.f;
#pragma unroll
      for (int k = 0; k < P; ++k) {
        const float v = __ldg(row + z[k]);
        sz += tz[k] * v;
        sdz += dz[k] * v;
      }
      sy += ty[j] * sz;
      sdy += dy[j] * sz;
      sydz += ty[j] * sdz;
    }
    fx += dx[i] * sy;
    fy += tx[i] * sdy;
    fz += tx[i] * sydz;
  }
  // Convert the gradient in mesh coordinates to Cartesian force.
  const float gx = K.x * fx, gy = K.y * fy, gz = K.z * fz;
  force[a] = -c * gx * invL.x;
  force[n + a] = -c * (gx * r.x + gy * invL.y);
  force[2 * n + a] = -c * (gx * r.y + gy * r.z + gz * invL.z);
}

template <int P>
__global__ void disp_gather_kernel(int size, const int* __restrict__ active, const float4* __restrict__ pos,
                                 const float* __restrict__ coeff, float3 invL, float3 r, int3 K,
                                 const float* __restrict__ phi, float* __restrict__ force, int n) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= size) return;
  const int a = active[tid];
  const float c = coeff[a];
  disp_gather_atom<P, false>(a, pos[a], c, invL, r, K, phi, force, n);
}

constexpr int kGatherThreads = 128;
constexpr int kGatherLanesPerCell = 64;

template <int P>
__global__ void disp_gather_cells(int nCells, CellView cv, const float4* __restrict__ pos, const float* __restrict__ coeff,
                                 float3 invL, float3 r, int3 K, const float* __restrict__ phi,
                                 float* __restrict__ force, int n) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int cell = t / kGatherLanesPerCell;
  if (cell >= nCells) return;
  const int first = cell * cv.cap, count = cv.count[cell];
  const int rank = t % kGatherLanesPerCell;
  if (rank >= count) return;
  const int a = cv.atom[first + rank];
  const float c = coeff[a];
  // The force buffer is zero-initialized. Inactive atoms never contribute.
  if (c != 0.f) disp_gather_atom<P, true>(a, pos[a], c, invL, r, K, phi, force, n);
}

// |b(m)|^2 of order-P B-spline interpolation (Essmann et al., eq. 4.4)
std::vector<double> moduli(int K, int P) {
  std::vector<double> out(K);
  // B-spline values at integer points, M_P(k+1) for k = 0..P-1: the device recursion at w = 0
  std::vector<double> data(P, 0.0);
  const double w = 0.0;
  data[P - 1] = 0.0;
  data[1] = w;
  data[0] = 1.0 - w;
  for (int j = 3; j < P; ++j) {
    const double div = 1.0 / (j - 1);
    data[j - 1] = div * w * data[j - 2];
    for (int k = 1; k < j - 1; ++k) data[j - k - 1] = div * ((w + k) * data[j - k - 2] + (j - k - w) * data[j - k - 1]);
    data[0] = div * (1.0 - w) * data[0];
  }
  {
    const double div = 1.0 / (P - 1);
    data[P - 1] = div * w * data[P - 2];
    for (int k = 1; k < P - 1; ++k) data[P - k - 1] = div * ((w + k) * data[P - k - 2] + (P - k - w) * data[P - k - 1]);
    data[0] = div * (1.0 - w) * data[0];
  }
  for (int m = 0; m < K; ++m) {
    std::complex<double> s(0, 0);
    for (int k = 0; k < P - 1; ++k) s += data[k] * std::polar(1.0, 2 * M_PI * m * k / K);
    double v = std::norm(s);
    out[m] = v;
  }
  for (int m = 0; m < K; ++m)  // interpolate the rare zeros (even P at the Nyquist point)
    if (out[m] < 1e-7) out[m] = 0.5 * (out[(m - 1 + K) % K] + out[(m + 1) % K]);
  return out;
}

bool fft_friendly(int n) {  // even, factors 2 and 3 (odd sizes were less accurate; radix 5 and 7 slower in cuFFT)
  if (n % 2) return false;
  for (int f : {2, 3}) while (n % f == 0) n /= f;
  return n == 1;
}

}  // namespace

double dispersion_beta(double cutoff, double tolerance) {
  // OpenMM's choice for LJPME (the same rule as for Coulomb PME): beta = sqrt(-ln(2 tol)) / cutoff
  return std::sqrt(-std::log(2.0 * tolerance)) / cutoff;
}

std::array<int, 3> openmm_pme_grid(const std::array<double, 3>& box, double alpha, double tolerance) {
  auto smooth = [](int n) {
    for (int f : {2, 3, 5, 7, 11, 13}) while (n % f == 0) n /= f;  // OpenMM's legal FFT sizes (CUDA, VkFFT)
    return n == 1;
  };
  std::array<int, 3> K;
  for (int d = 0; d < 3; ++d) {
    int k = std::max(6, (int)std::ceil(2.0 * alpha * box[d] / (3.0 * std::pow(tolerance, 0.2))));
    while (!smooth(k)) ++k;
    K[d] = k;
  }
  return K;
}

std::array<int, 3> dispersion_grid(const std::array<double, 3>& box, double beta, double tolerance) {
  // OpenMM: K = ceil(beta L / (3 tol^(1/5))) ... chosen so that the mesh aliasing error matches the tolerance.
  std::array<int, 3> K;
  for (int d = 0; d < 3; ++d) {
    // OpenMM's size, then the largest even 2-3-smooth size not above it (measured accurate enough and faster)
    int k = (int)std::ceil(beta * box[d] / (3.0 * std::pow(tolerance, 0.2)));
    k = std::max(k, 12);
    while (k > 12 && !fft_friendly(k)) --k;
    K[d] = k;
  }
  return K;
}

DispPme::DispPme(const std::vector<float>& c, std::array<int, 3> grid, double beta, const std::array<double, 3>& box,
                 const std::vector<float4>* pos, int order, bool coulomb, const std::array<double, 3>& tilt)
    : n_((int)c.size()), order_(order), coulomb_(coulomb), K_(grid), beta_(beta), tilt_(tilt) {
  if (order != 4 && order != 5) fail("mesh B-spline order must be 4 or 5");
  for (float v : c) { sumC_ += v; sumC2_ += (double)v * v; }
  c_.upload(c);
  std::vector<int> act;
  for (int a = 0; a < n_; ++a) if (c[a] != 0.f) act.push_back(a);
  if (pos) {  // spatial order in reciprocal box coordinates
    const double r10 = -tilt[0] / (box[0] * box[1]);
    const double r20 = (tilt[0] * tilt[2] - tilt[1] * box[1]) / (box[0] * box[1] * box[2]);
    const double r21 = -tilt[2] / (box[1] * box[2]);
    auto key = [&](int a) {
      const float4 p = (*pos)[a];
      auto cell = [&](double f, int k) { f -= std::floor(f); return std::min(k - 1, (int)(f * k)) / 4; };
      const long cx = cell(p.x / box[0] + p.y * r10 + p.z * r20, K_[0]);
      const long cy = cell(p.y / box[1] + p.z * r21, K_[1]), cz = cell(p.z / box[2], K_[2]);
      return (cx * 4096 + cy) * 4096 + cz;
    };
    std::stable_sort(act.begin(), act.end(), [&](int x, int y) { return key(x) < key(y); });
  }
  nActive_ = (int)act.size();
  active_.upload(act.empty() ? std::vector<int>{0} : act);
  const int nz = K_[2] / 2 + 1;
  grid_.resize((size_t)K_[0] * K_[1] * K_[2]);
  spectrum_.resize((size_t)K_[0] * K_[1] * nz);
  make_influence(box);
  if (cufftPlan3d(&fwd_, K_[0], K_[1], K_[2], CUFFT_R2C) != CUFFT_SUCCESS ||
      cufftPlan3d(&bwd_, K_[0], K_[1], K_[2], CUFFT_C2R) != CUFFT_SUCCESS)
    fail("PME: cuFFT plan failed");
  log_printf("# %s mesh: grid %d x %d x %d, beta %.4f /A, B-spline order %d\n", coulomb_ ? "Coulomb PME" : "LJ-PME dispersion",
              K_[0], K_[1], K_[2], beta, order_);
}

void DispPme::make_influence(const std::array<double, 3>& box) {
  const int P = order_;
  const double beta = beta_;
  volume_ = box[0] * box[1] * box[2];
  // OpenMM's reciprocal box of the reduced vectors a = (ax,0,0), b = (bx,by,0), c = (cx,cy,cz)
  const double vax = box[0], vby = box[1], vcz = box[2], vbx = tilt_[0], vcx = tilt_[1], vcy = tilt_[2];
  const double R00 = 1.0 / vax, R11 = 1.0 / vby, R22 = 1.0 / vcz;
  const double R10 = -vbx / (vax * vby), R20 = (vbx * vcy - vby * vcx) / (vax * vby * vcz), R21 = -vcy / (vby * vcz);
  invL_ = make_float3((float)R00, (float)R11, (float)R22);
  rOff_ = make_float3((float)R10, (float)R20, (float)R21);
  if (coulomb_)
    selfEnergy_ = -beta / std::sqrt(M_PI) * sumC2_;  // no neutralising-background term, as OpenMM
  else
    selfEnergy_ = std::pow(beta, 6) / 12.0 * sumC2_;
  const int nz = K_[2] / 2 + 1;
  std::vector<double> bx = moduli(K_[0], P), by = moduli(K_[1], P), bz = moduli(K_[2], P);
  std::vector<float> G((size_t)K_[0] * K_[1] * nz);
  const double pref = coulomb_ ? 1.0 / (M_PI * volume_) : -std::pow(M_PI, 1.5) * beta * beta * beta / volume_;
  for (int x = 0; x < K_[0]; ++x)
    for (int y = 0; y < K_[1]; ++y)
      for (int z = 0; z < nz; ++z) {
        const int mx = x <= K_[0] / 2 ? x : x - K_[0], my = y <= K_[1] / 2 ? y : y - K_[1];
        const double mhx = mx * R00, mhy = mx * R10 + my * R11, mhz = mx * R20 + my * R21 + z * R22;
        const double m2 = mhx * mhx + mhy * mhy + mhz * mhz;
        double f;
        if (coulomb_) {
          f = m2 > 0 ? std::exp(-M_PI * M_PI * m2 / (beta * beta)) / m2 : 0.0;
        } else {
          const double b = M_PI * std::sqrt(m2) / beta, b2 = b * b;
          f = ((1 - 2 * b2) * std::exp(-b2) + 2 * b2 * b * std::sqrt(M_PI) * std::erfc(b)) / 3.0;
        }
        G[((size_t)x * K_[1] + y) * nz + z] = (float)(pref * f / (bx[x] * by[y] * bz[z]));
      }
  influence_.upload(G);
}

void DispPme::set_box(const std::array<double, 3>& box, const std::array<double, 3>& tilt) {
  tilt_ = tilt;
  make_influence(box);
}

DispPme::~DispPme() {
  if (fwd_) cufftDestroy(fwd_);
  if (bwd_) cufftDestroy(bwd_);
}

void DispPme::compute(const CellView& cv, const float4* pos, float3* force, double* energy, bool withEnergy,
                      cudaStream_t s) {
  spread_and_kspace(cv, pos, energy, withEnergy, s);
  gather(cv, pos, force, s);
}

void DispPme::spread_and_kspace(const CellView& cv, const float4* pos, double* energy, bool withEnergy,
                               cudaStream_t s) {
  if (!nActive_) return;
  const int3 K = make_int3(K_[0], K_[1], K_[2]);
  const int nz = K_[2] / 2 + 1, total = K_[0] * K_[1] * nz;
  auto* fixed = gridFixed_.size() ? gridFixed_.data() : nullptr;
  if (!fixed) grid_.zero(s);
  // The mesh is hidden behind the all-pairs kernel on the small-box path.
  const bool planes = order_ == 5 && cv.nSlots > 0;
  auto spread = planes ? (fixed ? disp_spread_planes5<true> : disp_spread_planes5<false>)
              : order_ == 4 ? (fixed ? disp_spread_kernel<4, true> : disp_spread_kernel<4, false>)
                            : (fixed ? disp_spread_kernel<5, true> : disp_spread_kernel<5, false>);
  const int lanes = planes ? 16 : 32;
  spread<<<blocks_for((long)nActive_ * lanes, 128), 128, 0, s>>>(nActive_, active_.data(), pos, c_.data(), invL_, rOff_,
                                                              K, grid_.data(), fixed);
  if (fixed) {
    const int ng = (int)grid_.size();
    det_to_float_kernel<<<blocks_for(ng, 256), 256, 0, s>>>(ng, fixed, grid_.data());
  }
  CUDA_CHECK_LAUNCH();
  cufftSetStream(fwd_, s);
  cufftSetStream(bwd_, s);
  if (cufftExecR2C(fwd_, grid_.data(), reinterpret_cast<cufftComplex*>(spectrum_.data())) != CUFFT_SUCCESS)
    fail("LJ-PME: forward FFT failed");
  auto kspace = withEnergy && energy ? disp_kspace_kernel<true> : disp_kspace_kernel<false>;
  kspace<<<blocks_for(total, 256), 256, 0, s>>>(K, nz, influence_.data(), spectrum_.data(), energy);
  CUDA_CHECK_LAUNCH();
  if (cufftExecC2R(bwd_, reinterpret_cast<cufftComplex*>(spectrum_.data()), grid_.data()) != CUFFT_SUCCESS)
    fail("LJ-PME: inverse FFT failed");
}

void DispPme::gather(const CellView& cv, const float4* pos, float3* force, cudaStream_t s) {
  if (!nActive_) {
    CUDA_CHECK(cudaMemsetAsync(force, 0, (size_t)n_ * sizeof(float3), s));
    return;
  }
  const int3 K = make_int3(K_[0], K_[1], K_[2]);
  if (uses_live_gather(cv)) {
    auto gather = order_ == 4 ? disp_gather_cells<4> : disp_gather_cells<5>;
    const int nCells = cv.nSlots / cv.cap;
    const int blocks = blocks_for((long)nCells * kGatherLanesPerCell, kGatherThreads);
    gather<<<blocks, kGatherThreads, 0, s>>>(nCells, cv, pos, c_.data(), invL_, rOff_, K, grid_.data(),
                                           reinterpret_cast<float*>(force), n_);
    CUDA_CHECK_LAUNCH();
    return;
  }
  auto gather = order_ == 4 ? disp_gather_kernel<4> : disp_gather_kernel<5>;
  gather<<<blocks_for(nActive_, 128), 128, 0, s>>>(nActive_, active_.data(), pos, c_.data(), invL_, rOff_, K, grid_.data(),
                                                   reinterpret_cast<float*>(force), n_);
  CUDA_CHECK_LAUNCH();
}

}  // namespace acemd
