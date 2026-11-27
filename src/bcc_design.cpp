// LJ-PME dispersion influence on the BCC (two-coset) mesh, designed at setup for the box and the Coulomb
// mesh's assignment shape (the Coulomb profile itself is fitted by bcc_ortho.cpp). C++ port of tools/si_tune.py
// (ft_prepare, weights) for the assignment transform; no coordinates, forces or energies enter.
#include "bcc_design.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace acemd {
namespace {

constexpr double kPi = 3.14159265358979323846;

void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.resize(n);
  w.resize(n);
  for (int i = 0; i < n; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), pp = 0;
    for (int it = 0; it < 100; ++it) {
      double p1 = 1, p2 = 0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1) * z * p2 - (j - 1.0) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1);
      const double z1 = z;
      z = z1 - p1 / pp;
      if (std::fabs(z - z1) < 1e-15) break;
    }
    x[i] = -z;   // ascending, like numpy.polynomial.legendre.leggauss
    w[i] = 2 / ((1 - z * z) * pp * pp);
  }
}

// si_tune.weights for the 4-point C1 assignment, parameters c[0..4], at points t (rows of 4 weights)
void weights4(const std::vector<double>& t, const double* c, std::vector<double>& w) {
  w.resize(t.size() * 4);
  for (size_t g = 0; g < t.size(); ++g) {
    const double tt = t[g], v = c[0], x = 2 * tt - 1, r = x * x, gg = (1 - r) * (1 - r);
    const double s = (v - tt * (1 - tt)) / 2 + gg * (c[1] + c[3] * r);
    double d = x * (1. / 8 - 3 * v / 4 + (v / 4 - 1. / 8) * r + gg * (c[2] + c[4] * r));
    const double a = (s + d) / 2;
    d = (s - d) / 2;
    w[g * 4 + 0] = a;
    w[g * 4 + 1] = 1 - tt - 2 * a + d;
    w[g * 4 + 2] = tt + a - 2 * d;
    w[g * 4 + 3] = d;
  }
}

// 1D Fourier transform of the assignment at integer modes 0..mk (si_tune.ft_prepare @ weights)
struct AxisFT {
  int N, mk;
  std::vector<double> t, wq;
  AxisFT(int N_, int mk_) : N(N_), mk(mk_) {
    std::vector<double> x;
    gauss_legendre(64, x, wq);
    t.resize(64);
    for (int g = 0; g < 64; ++g) t[g] = (x[g] + 1) * .5;
  }
  std::vector<double> operator()(const double* c) const {
    std::vector<double> w;
    weights4(t, c, w);
    std::vector<double> u(mk + 1, 0.0);
    const int nodes[4] = {-1, 0, 1, 2};
    for (int k = 0; k <= mk; ++k) {
      double s = 0;
      for (int g = 0; g < 64; ++g)
        for (int n = 0; n < 4; ++n) s += std::cos(k * 2 * kPi / N * (nodes[n] - t[g])) * wq[g] / 2 * w[g * 4 + n];
      u[k] = s;
    }
    return u;
  }
};

}  // namespace

// Dispersion (LJ-PME, OpenMM's Gaussian split) on the same BCC lattice and assignment as the Coulomb mesh.
// For each mesh mode and each alias parity p, the influence that minimises the alias error of the mesh force
// (point sources, uniform phases; the same construction as the Coulomb green functions) is
//   G_p(k) = sum_{s in p} W^2 k^2 D(k_s) / [ (sum_{s in p} W^2) (sum_{s in p} W^2 k^2) ],
//   D(k) = -(pi^(3/2) beta^3 / V) f(pi |k| / beta),  f(b) = [(1 - 2b^2) e^(-b^2) + 2 b^3 sqrt(pi) erfc(b)] / 3,
// with k = m/L (no 2 pi) and W the two-coset assignment transform. G(0) = 0: the k = 0 term is the constant
// D(0) (sum c)^2 / 2, returned in constant together with the self term beta^6/12 sum c^2 and the mean mesh
// self-energy correction (ideal diagonal minus the phase-averaged mesh diagonal, as for Coulomb).
BccDispersion design_bcc_dispersion(const double* Lbox, const std::vector<double>& si, double beta, int N) {
  constexpr int M = 2;
  const int H = N / 2, h = N / 2 + 1;
  const double V = Lbox[0] * Lbox[1] * Lbox[2];
  const double pref = -std::pow(kPi, 1.5) * beta * beta * beta / V;
  auto D = [&](double k2) {
    const double b = kPi * std::sqrt(k2) / beta, b2 = b * b;
    return pref * ((1 - 2 * b2) * std::exp(-b2) + 2 * b2 * b * std::sqrt(kPi) * std::erfc(b)) / 3.0;
  };
  const AxisFT ft(N, H + M * N);
  const std::vector<double> u = ft(si.data());
  BccDispersion out;
  out.plus.assign((size_t)N * N * h, 0.0);
  out.minus.assign((size_t)N * N * h, 0.0);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < h; ++k) {
        if (!i && !j && !k) continue;
        const int b[3] = {i <= H ? i : i - N, j <= H ? j : j - N, k};
        double num[2] = {0, 0}, w2s[2] = {0, 0}, w2k[2] = {0, 0};
        for (int sx = -M; sx <= M; ++sx)
          for (int sy = -M; sy <= M; ++sy)
            for (int sz = -M; sz <= M; ++sz) {
              const int m[3] = {b[0] + sx * N, b[1] + sy * N, b[2] + sz * N};
              const double W = u[std::abs(m[0])] * u[std::abs(m[1])] * u[std::abs(m[2])], W2 = W * W;
              double k2 = 0;
              for (int d = 0; d < 3; ++d) k2 += (m[d] / Lbox[d]) * (m[d] / Lbox[d]);
              const int par = ((sx + sy + sz) % 2 + 2) % 2;
              num[par] += W2 * k2 * D(k2);
              w2s[par] += W2;
              w2k[par] += W2 * k2;
            }
        const size_t o = ((size_t)i * N + j) * h + k;
        for (int par = 0; par < 2; ++par) {
          const double den = w2s[par] * w2k[par];
          (par ? out.minus : out.plus)[o] = den > 1e-30 ? num[par] / den : 0.0;
        }
      }
  // ideal diagonal: sum over all non-zero lattice modes of D (Gaussian decay; |b| < 7 suffices)
  double ideal = 0;
  const int mmax[3] = {(int)std::ceil(7 * beta / kPi * Lbox[0]) + 1, (int)std::ceil(7 * beta / kPi * Lbox[1]) + 1,
                       (int)std::ceil(7 * beta / kPi * Lbox[2]) + 1};
  for (int x = -mmax[0]; x <= mmax[0]; ++x)
    for (int y = -mmax[1]; y <= mmax[1]; ++y)
      for (int z = -mmax[2]; z <= mmax[2]; ++z) {
        if (!x && !y && !z) continue;
        const double k2 = (x / Lbox[0]) * (x / Lbox[0]) + (y / Lbox[1]) * (y / Lbox[1]) + (z / Lbox[2]) * (z / Lbox[2]);
        ideal += D(k2);
      }
  // phase-averaged mesh diagonal (as in the Coulomb self correction)
  const int m = 8;
  const AxisFT ft2(N, N * m + h - 1);
  const std::vector<double> u2 = ft2(si.data());
  std::vector<double> total(N, 0.0), sgn(N, 0.0);
  for (int i = 0; i < N; ++i) {
    const int ks = i > N / 2 ? i - N : i;
    for (int r = 0; r <= 2 * m; ++r) {
      const double cc = u2[std::abs(ks + (r - m) * N)] * u2[std::abs(ks + (r - m) * N)];
      total[i] += cc;
      sgn[i] += (r % 2 == 0) ? cc : -cc;
    }
  }
  std::vector<double> P = out.plus, Mi = out.minus;
  for (int z : {0, H})
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) {
        const bool swap = ((((i == H) + (j == H)) + (z == H)) & 1) != 0;
        const int iv = (N - i) % N, jv = (N - j) % N;
        const size_t o = ((size_t)i * N + j) * h + z, ov = ((size_t)iv * N + jv) * h + z;
        P[o] = .5 * (out.plus[o] + (swap ? out.minus[ov] : out.plus[ov]));
        Mi[o] = .5 * (out.minus[o] + (swap ? out.plus[ov] : out.minus[ov]));
      }
  double avg = 0;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < h; ++k) {
        const size_t o = ((size_t)i * N + j) * h + k;
        const double T = total[i] * total[j] * total[k], S = sgn[i] * sgn[j] * sgn[k];
        const double mlt = (k == 0 || k == h - 1) ? 1.0 : 2.0;
        avg += .5 * ((P[o] + Mi[o]) * T + (P[o] - Mi[o]) * S) * mlt;
      }
  out.selfPerC2 = std::pow(beta, 6) / 12.0 + 0.5 * (ideal - avg);
  out.zeroMode = 0.5 * pref / 3.0;  // times (sum c)^2
  return out;
}

}  // namespace acemd

