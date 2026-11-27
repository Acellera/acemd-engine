#include "restraints.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "fixed_point.cuh"
#include "log.hpp"

namespace acemd {
namespace {

constexpr int kThreads = 128;
__device__ unsigned long long* gRestraintFixed = nullptr;

__device__ __forceinline__ void add_force(float* p, int idx, float v) {
  if (unsigned long long* q = gRestraintFixed) det_add(q + idx, v);
  else atomicAdd(p + idx, v);
}

__device__ float restraint_k(int r, long long step, const int2* range, const long long* spStep, const float* spK) {
  const int2 rg = range[r];
  if (step >= spStep[rg.y - 1]) return spK[rg.y - 1];
  for (int j = rg.x; j + 1 < rg.y; ++j)
    if (step >= spStep[j] && step < spStep[j + 1])
      return spK[j] + (spK[j + 1] - spK[j]) * float(step - spStep[j]) / float(spStep[j + 1] - spStep[j]);
  return spK[rg.x];
}

__device__ __forceinline__ float3 unwrap(float4 p, int4 img, const Box& b) {
  const float3 s = image_shift(img, b);
  return make_float3(p.x + s.x, p.y + s.y, p.z + s.z);
}

// One block per COM group: centre of mass of the unwrapped positions.
__global__ void com_kernel(const int2* range, const int* atoms, const float* w, const float4* pos, const int4* images,
                           Box box, double* com, float* comForce) {
  const int g = blockIdx.x;
  const int2 rg = range[g];
  double s[3] = {0, 0, 0};
  for (int k = rg.x + threadIdx.x; k < rg.y; k += blockDim.x) {
    const int a = atoms[k];
    const float3 u = unwrap(pos[a], images[a], box);
    s[0] += (double)w[k] * u.x;
    s[1] += (double)w[k] * u.y;
    s[2] += (double)w[k] * u.z;
  }
  for (int d = 0; d < 3; ++d) {
    double v = s[d];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(com + 3 * g + d, v);
  }
  if (threadIdx.x < 3) comForce[3 * g + threadIdx.x] = 0.0f;
}

__global__ void restraint_kernel(int nEntries, const int* entryAtom, const int* entryRestraint, const float4* entryRef,
                                 const int4* axes, const float4* halfWidth, const float4* offset, const float4* point,
                                 const int* comSlot, const double* com, float* comForce, const int2* setRange,
                                 const long long* spStep, const float* spK, const unsigned long long* stepPtr,
                                 long long stepOffset, const float4* pos, const int4* images, Box box, int n,
                                 float* force, double* energy, bool withEnergy) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= nEntries) return;
  const int a = entryAtom[e], r = entryRestraint[e];
  long long step = stepPtr ? (long long)(*stepPtr) - stepOffset : 0;
  if (step < 0) step = 0;
  const float k = restraint_k(r, step, setRange, spStep, spK);
  const int4 ax = axes[r];
  const float4 hw = halfWidth[r], off = offset[r];
  float3 c;
  if (ax.w == 0) c = make_float3(entryRef[e].x, entryRef[e].y, entryRef[e].z);
  else if (ax.w == 1) c = make_float3(point[r].x + off.x, point[r].y + off.y, point[r].z + off.z);
  else {
    const int g = comSlot[r];
    c = make_float3((float)com[3 * g] + off.x, (float)com[3 * g + 1] + off.y, (float)com[3 * g + 2] + off.z);
  }
  const float3 x = unwrap(pos[a], images[a], box);
  const int mode[3] = {ax.x, ax.y, ax.z};
  const float xs[3] = {x.x, x.y, x.z}, cs[3] = {c.x, c.y, c.z}, h[3] = {hw.x, hw.y, hw.z};
  const float L[3] = {box.L.x, box.L.y, box.L.z};
  float f[3] = {0, 0, 0}, en = 0;
  for (int d = 0; d < 3; ++d) {
    if (!mode[d]) continue;
    float diff = xs[d] - cs[d], dist, grad;
    if (mode[d] == 1) {
      diff -= L[d] * rintf(diff / L[d]);
      dist = fabsf(diff) - h[d];
      grad = diff >= 0 ? 1.0f : -1.0f;
    } else if (mode[d] == 2) {
      dist = diff - h[d];
      grad = 1.0f;
    } else {
      dist = -diff - h[d];
      grad = -1.0f;
    }
    if (dist <= 0) continue;
    en += k * dist * dist;
    f[d] = -2.0f * k * dist * grad;
  }
  float* fp = force;
  if (f[0] != 0) add_force(fp, a, f[0]);
  if (f[1] != 0) add_force(fp, n + a, f[1]);
  if (f[2] != 0) add_force(fp, 2 * n + a, f[2]);
  if (ax.w == 2) {
    const int g = comSlot[r];
    for (int d = 0; d < 3; ++d)
      if (f[d] != 0) atomicAdd(comForce + 3 * g + d, -f[d]);
  }
  if (withEnergy && en != 0) atomicAdd(energy + r, (double)en);
}

// Reaction force on each COM group, by mass
__global__ void com_force_kernel(int nComAtoms, const int* atoms, const float* w, const int* groupOf,
                                 const float* comForce, int n, float* force) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nComAtoms) return;
  const int a = atoms[k], g = groupOf[k];
  for (int d = 0; d < 3; ++d) {
    const float v = comForce[3 * g + d] * w[k];
    if (v != 0) add_force(force, d * n + a, v);
  }
}

}  // namespace

Restraints::Restraints(const std::vector<RestraintSpec>& specs, int natoms) : n_(natoms) {
  std::vector<int> eAtom, eRes, comAtom, comGroup;
  std::vector<float4> eRef, hwv, offv, ptv;
  std::vector<int4> axv;
  std::vector<int2> ranges, comRanges;
  std::vector<long long> spStep;
  std::vector<float> spK, comW;
  std::vector<int> comSlot;
  log_printf("# External forces (positional restraints)\n");
  for (size_t r = 0; r < specs.size(); ++r) {
    const RestraintSpec& p = specs[r];
    const auto& sp = p.setpoints;
    for (size_t j = 0; j + 1 < sp.size(); ++j)
      if (sp[j].first >= sp[j + 1].first) fail("restraint %zu: setpoints must be in increasing time order", r);
    setpoints_.push_back(sp);
    ranges.push_back(make_int2((int)spStep.size(), (int)(spStep.size() + sp.size())));
    for (auto& [st, k] : sp) { spStep.push_back(st); spK.push_back((float)k); }

    axv.push_back(make_int4(p.mode[0], p.mode[1], p.mode[2], p.kind));
    hwv.push_back(make_float4((float)(p.width[0] / 2), (float)(p.width[1] / 2), (float)(p.width[2] / 2), 0));
    offv.push_back(make_float4((float)p.offset[0], (float)p.offset[1], (float)p.offset[2], 0));
    ptv.push_back(make_float4((float)p.point[0], (float)p.point[1], (float)p.point[2], 0));
    if (p.kind == 2) {
      double m = 0;
      for (double w : p.centerWeights) m += w;
      if (!(m > 0)) fail("restraint %zu: the centre selection has no mass", r);
      comSlot.push_back(nCom_);
      comRanges.push_back(make_int2((int)comAtom.size(), (int)(comAtom.size() + p.centerAtoms.size())));
      for (size_t k = 0; k < p.centerAtoms.size(); ++k) {
        comAtom.push_back(p.centerAtoms[k]);
        comW.push_back((float)(p.centerWeights[k] / m));
        comGroup.push_back(nCom_);
      }
      ++nCom_;
    } else {
      comSlot.push_back(-1);
    }
    for (size_t k = 0; k < p.atoms.size(); ++k) {
      eAtom.push_back(p.atoms[k]);
      eRes.push_back((int)r);
      eRef.push_back(p.kind == 0 ? make_float4((float)p.ref[k][0], (float)p.ref[k][1], (float)p.ref[k][2], 0)
                                 : make_float4(0, 0, 0, 0));
    }
    log_printf("#   %zu: \"%s\" (%zu atoms), centre %s, width [%.2f, %.2f, %.2f] A\n", r, p.sel.c_str(), p.atoms.size(),
                p.kind == 0   ? "reference positions"
                : p.kind == 1 ? strfmt("[%.2f, %.2f, %.2f]", p.point[0] + p.offset[0], p.point[1] + p.offset[1],
                                       p.point[2] + p.offset[2]).c_str()
                              : strfmt("centre of mass of %zu atoms", p.centerAtoms.size()).c_str(),
                p.width[0], p.width[1], p.width[2]);
  }
  nRestraints_ = (int)specs.size();
  nEntries_ = (int)eAtom.size();
  entryAtom_.upload(eAtom);
  entryRestraint_.upload(eRes);
  entryRef_.upload(eRef);
  rAxes_.upload(axv);
  rHalfWidth_.upload(hwv);
  rOffset_.upload(offv);
  rPoint_.upload(ptv);
  rSetRange_.upload(ranges);
  spStep_.upload(spStep);
  spK_.upload(spK);
  rComSlot_.upload(comSlot);
  if (nCom_) {
    comRange_.upload(comRanges);
    comAtom_.upload(comAtom);
    comWeight_.upload(comW);
    // reuse entryRestraint-like map: group of each COM atom
    comGroupOf_.upload(comGroup);
    comPos_.resize(3 * nCom_);
    comForce_.resize(3 * nCom_);
  }
  set_deterministic(false);  // clear a fixed-point buffer pointer left by an earlier simulation in this process
}

void Restraints::compute(const float4* pos, const int4* images, const Box& box, float3* force, double* energy,
                         bool withEnergy, const unsigned long long* stepPtr, long long stepOffset, cudaStream_t s) {
  CUDA_CHECK(cudaMemsetAsync(force, 0, sizeof(float) * 3 * n_, s));
  if (nCom_) {
    CUDA_CHECK(cudaMemsetAsync(comPos_.data(), 0, sizeof(double) * 3 * nCom_, s));
    com_kernel<<<nCom_, 256, 0, s>>>(comRange_.data(), comAtom_.data(), comWeight_.data(), pos, images, box,
                                     comPos_.data(), comForce_.data());
  }
  restraint_kernel<<<blocks_for(nEntries_, kThreads), kThreads, 0, s>>>(
      nEntries_, entryAtom_.data(), entryRestraint_.data(), entryRef_.data(), rAxes_.data(), rHalfWidth_.data(),
      rOffset_.data(), rPoint_.data(), rComSlot_.data(), comPos_.data(), comForce_.data(), rSetRange_.data(),
      spStep_.data(), spK_.data(), stepPtr, stepOffset, pos, images, box, n_, reinterpret_cast<float*>(force), energy,
      withEnergy);
  if (nCom_)
    com_force_kernel<<<blocks_for((long)comAtom_.size(), kThreads), kThreads, 0, s>>>(
        (int)comAtom_.size(), comAtom_.data(), comWeight_.data(), comGroupOf_.data(), comForce_.data(), n_,
        reinterpret_cast<float*>(force));
  if (fixed_.size())
    det_to_float_kernel<<<blocks_for(3 * n_, 256), 256, 0, s>>>(3 * n_, fixed_.data(), reinterpret_cast<float*>(force));
  CUDA_CHECK_LAUNCH();
}

void Restraints::set_deterministic(bool on) {
  if (on) { fixed_.resize(3 * (size_t)n_); fixed_.zero(); }
  unsigned long long* p = on ? fixed_.data() : nullptr;
  CUDA_CHECK(cudaMemcpyToSymbol(gRestraintFixed, &p, sizeof(p)));
}

double Restraints::k_at(int r, long step) const {
  const auto& sp = setpoints_[r];
  if (step >= sp.back().first) return sp.back().second;
  for (size_t j = 0; j + 1 < sp.size(); ++j)
    if (step >= sp[j].first && step < sp[j + 1].first)
      return sp[j].second + (sp[j + 1].second - sp[j].second) * double(step - sp[j].first) / double(sp[j + 1].first - sp[j].first);
  return sp[0].second;
}

}  // namespace acemd
