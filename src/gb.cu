// Generalized Born implicit solvent: see gb.hpp. Three all-pairs passes, one thread per atom (implicit-solvent
// systems are small): Born radii, energies and dE/dB, then the chain rule through the Born integrals.
#include "gb.hpp"

#include <cmath>

#include "log.hpp"

namespace acemd {
namespace {

constexpr int kThreads = 128;
constexpr double kKjToKcal = 1.0 / 4.184;
constexpr double kForceNmToA = kKjToKcal * 0.1;  // kJ/mol/nm -> kcal/mol/A

struct GbDev {
  int n, model;
  double alpha, beta, gamma, k, sa, probe, offset, rc2, invRc;
};

// Born integral term of atom i from atom j (OpenMM's I: or1 = or_i, sr2 = sr_j) and its r derivative
__device__ __forceinline__ double born_term(double r, double ori, double srj, double* dIdr) {
  if (r + srj < ori) { *dIdr = 0.0; return 0.0; }
  const double U = r + srj, D = fabs(r - srj);
  const bool lFromD = D > ori;
  const double L = lFromD ? D : ori, dL = lFromD ? (r > srj ? 1.0 : -1.0) : 0.0;
  const double iL = 1.0 / L, iU = 1.0 / U, lnLU = log(L / U), s2r = srj * srj / r;
  const double t = iU * iU - iL * iL;
  const double I = 0.5 * (iL - iU + 0.25 * (r - s2r) * t + 0.5 * lnLU / r);
  const double da = -dL * iL * iL + iU * iU;
  const double db = 0.25 * (1.0 + s2r / r) * t + 0.25 * (r - s2r) * (-2.0 * iU * iU * iU + 2.0 * dL * iL * iL * iL);
  const double dc = 0.5 * ((dL * iL - iU) / r - lnLU / (r * r));
  *dIdr = 0.5 * (da + db + dc);
  return I;
}

__device__ __forceinline__ double3 nm_pos(float4 p) { return make_double3(0.1 * p.x, 0.1 * p.y, 0.1 * p.z); }

__global__ void born_kernel(GbDev g, const float4* __restrict__ pos, const double* __restrict__ orad,
                            const double* __restrict__ srad, double* B, double* dBdI) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.n) return;
  const double3 xi = nm_pos(pos[i]);
  const double ori = orad[i];
  double I = 0.0;
  for (int j = 0; j < g.n; ++j) {
    if (j == i) continue;
    const double3 xj = nm_pos(pos[j]);
    const double dx = xj.x - xi.x, dy = xj.y - xi.y, dz = xj.z - xi.z, r2 = dx * dx + dy * dy + dz * dz;
    if (g.rc2 > 0 && r2 >= g.rc2) continue;
    double d;
    I += born_term(sqrt(r2), ori, srad[j], &d);
  }
  if (g.model == 1) {  // HCT
    const double b = 1.0 / (1.0 / ori - I);
    B[i] = b;
    dBdI[i] = b * b;
  } else {  // OBC
    const double R = ori + g.offset, psi = I * ori;
    const double th = tanh(g.alpha * psi - g.beta * psi * psi + g.gamma * psi * psi * psi);
    const double b = 1.0 / (1.0 / ori - th / R);
    B[i] = b;
    dBdI[i] = b * b * (1.0 - th * th) * (g.alpha - 2.0 * g.beta * psi + 3.0 * g.gamma * psi * psi) * ori / R;
  }
}

__global__ void gb_energy_kernel(GbDev g, const float4* __restrict__ pos, const double* __restrict__ q,
                                 const double* __restrict__ orad, const double* __restrict__ B, double* dEdB,
                                 float* force, double* energy, bool withEnergy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.n) return;
  const double3 xi = nm_pos(pos[i]);
  const double qi = q[i], Bi = B[i];
  double e = 0.0, dedb = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
  // self (polarization) and surface terms
  e += -0.5 * g.k * qi * qi / Bi;
  dedb += 0.5 * g.k * qi * qi / (Bi * Bi);
  if (g.sa > 0) {
    const double R = orad[i] + g.offset, rb = R / Bi, rb3 = rb * rb * rb;
    const double esa = g.sa * (R + g.probe) * (R + g.probe) * rb3 * rb3;
    e += esa;
    dedb += -6.0 * esa / Bi;
  }
  for (int j = 0; j < g.n; ++j) {
    if (j == i) continue;
    const double3 xj = nm_pos(pos[j]);
    const double dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z, r2 = dx * dx + dy * dy + dz * dz;
    if (g.rc2 > 0 && r2 >= g.rc2) continue;
    const double Bj = B[j], BB = Bi * Bj, ex = exp(-r2 / (4.0 * BB));
    const double f2 = r2 + BB * ex, f = sqrt(f2);
    const double kqq = g.k * qi * q[j];
    e += 0.5 * (-kqq * (1.0 / f - g.invRc));  // each pair is visited from both atoms
    const double dEdf = kqq / f2;
    const double dfdr_over_r = (1.0 - 0.25 * ex) / f;  // (df/dr)/r
    const double dfdBi = Bj * ex * (1.0 + r2 / (4.0 * BB)) / (2.0 * f);
    dedb += dEdf * dfdBi;
    const double w = -dEdf * dfdr_over_r;  // F_i = -dE/dr r_hat
    fx += w * dx; fy += w * dy; fz += w * dz;
  }
  dEdB[i] = dedb;
  force[i] += (float)(fx * kForceNmToA);
  force[g.n + i] += (float)(fy * kForceNmToA);
  force[2 * g.n + i] += (float)(fz * kForceNmToA);
  if (withEnergy) atomicAdd(energy, e * kKjToKcal);
}

__global__ void gb_chain_kernel(GbDev g, const float4* __restrict__ pos, const double* __restrict__ orad,
                                const double* __restrict__ srad, const double* __restrict__ dEdB,
                                const double* __restrict__ dBdI, float* force) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.n) return;
  const double3 xi = nm_pos(pos[i]);
  const double ori = orad[i], sri = srad[i], dEdIi = dEdB[i] * dBdI[i];
  double fx = 0.0, fy = 0.0, fz = 0.0;
  for (int j = 0; j < g.n; ++j) {
    if (j == i) continue;
    const double3 xj = nm_pos(pos[j]);
    const double dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z, r2 = dx * dx + dy * dy + dz * dz;
    if (g.rc2 > 0 && r2 >= g.rc2) continue;
    const double r = sqrt(r2);
    double di, dj;
    born_term(r, ori, srad[j], &di);   // I_i depends on r_ij
    born_term(r, orad[j], sri, &dj);   // I_j depends on r_ij
    const double dEdr = dEdIi * di + dEdB[j] * dBdI[j] * dj;
    const double w = -dEdr / r;
    fx += w * dx; fy += w * dy; fz += w * dz;
  }
  force[i] += (float)(fx * kForceNmToA);
  force[g.n + i] += (float)(fy * kForceNmToA);
  force[2 * g.n + i] += (float)(fz * kForceNmToA);
}

}  // namespace

GbForce::GbForce(const GbParams& p) : n_((int)p.charge.size()), p_(p) {
  if (p.model != 1 && p.model != 2) fail("implicit solvent: unsupported GB model");
  q_.upload(p.charge);
  or_.upload(p.offsetRadius);
  sr_.upload(p.scaledRadius);
  B_.resize(n_);
  dBdI_.resize(n_);
  dEdB_.resize(n_);
  log_printf("# Implicit solvent: GB %s, solute/solvent dielectric %.3g/%.3g, cutoff %s, %d atoms\n",
              p.model == 1 ? "HCT" : "OBC", p.soluteDielectric, p.solventDielectric,
              p.cutoff > 0 ? (std::to_string(p.cutoff * 10) + " A").c_str() : "none", n_);
}

void GbForce::compute(const float4* pos, float* force, double* energy, bool withEnergy, cudaStream_t s) {
  GbDev g{n_, p_.model, p_.alpha, p_.beta, p_.gamma,
          138.935485 * (1.0 / p_.soluteDielectric - 1.0 / p_.solventDielectric), p_.saEnergy, p_.probe, p_.offset,
          p_.cutoff > 0 ? p_.cutoff * p_.cutoff : 0.0, p_.cutoff > 0 ? 1.0 / p_.cutoff : 0.0};
  const int b = blocks_for(n_, kThreads);
  born_kernel<<<b, kThreads, 0, s>>>(g, pos, or_.data(), sr_.data(), B_.data(), dBdI_.data());
  gb_energy_kernel<<<b, kThreads, 0, s>>>(g, pos, q_.data(), or_.data(), B_.data(), dEdB_.data(), force, energy,
                                          withEnergy);
  gb_chain_kernel<<<b, kThreads, 0, s>>>(g, pos, or_.data(), sr_.data(), dEdB_.data(), dBdI_.data(), force);
  CUDA_CHECK_LAUNCH();
}

}  // namespace acemd
