#pragma once

#include "topology.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace acemd {

// F_ij = (12*A/r^13 - 6*B/r^7) phi(u), u=(a^-2-r^-2)/(a^-2-b^-2).
// In 0<u<1, phi=(1-u)^2*(1+2*u+u^2*(c0+c1*u)); outside, phi=1
// (u<=0) or 0 (u>=1). U is its analytic primitive with U(b)=0.
struct C2LjFit {
  double rms = std::numeric_limits<double>::infinity();
  double c0 = 0., c1 = 0.;
};

inline C2LjFit fit_c2_lj(const Topology& top, const std::array<double, 3>& box,
                        double a, double b, double s, double c) {
  // Pair-type moments (ordered; consistent counts in both integrals).
  std::vector<double> count(top.nLjTypes, 0.);
  for (int t : top.ljType) ++count[t];
  double sumA = 0., sumB = 0., aa = 0., ab = 0., bb = 0.;
  for (int i = 0; i < top.nLjTypes; ++i) for (int j = 0; j < top.nLjTypes; ++j) {
    const double n = count[i] * (count[j] - (i == j));
    if (n <= 0.) continue;
    const auto t = size_t(i) * top.nLjTypes + j;
    const double A = top.ljA[t], B = top.ljB[t];
    if ((A != 0. || B != 0.) && !(A > 0. && B > 0. && A < 15625. * B)) return {};  // 0 < sigma < 5 A
    sumA += n*A;
    sumB += n*B;
    aa += n*A*A;
    ab += n*A*B;
    bb += n*B*B;
  }
  // int(r^2 delta U) = int(r^3 delta F)/3, since the forces agree below
  // the first knot and both potentials are zero at and beyond the last.
  // Use non-excluded pairs for the moment; overcount them for the RMS screen.
  for (int i = 0; i < top.natoms; ++i) for (int j : top.exclusions[i]) {
    const auto t = size_t(top.ljType[i]) * top.nLjTypes + top.ljType[j];
    sumA -= top.ljA[t];
    sumB -= top.ljB[t];
  }
  if (!(sumB > 0.)) return {};
  auto dot = [&](const std::array<double, 2>& x, const std::array<double, 2>& y) {
    return x[0] * (aa*y[0] + ab*y[1]) + x[1] * (ab*y[0] + bb*y[1]);
  };
  const double aInv2 = 1/(a*a), bInv2 = 1/(b*b), dif = aInv2-bInv2;
  double knots[]{a, b, s, c};
  std::sort(knots, knots+4);
  double m00 = 0., m01 = 0., m11 = 0., h0 = 0., h1 = 0.;
  double d0 = 0., scale = 0., m0 = 0., m1 = 0.;
  // Simpson quadrature on each interval between knots. The target is the
  // negative radial derivative of OpenMM's quintic-switched LJ potential.
  for (int l = 0; l < 3; ++l) if (knots[l+1] > knots[l]) for (int j = 0; j <= 96; ++j) {
    const double h = (knots[l+1]-knots[l])/96, r = knots[l] + h*j;
    const double ir = 1/r, ir2 = ir*ir, ir6 = ir2*ir2*ir2;
    const double u = std::clamp((aInv2-ir2)/dif, 0., 1.), v = 1-u, V = v*v;
    const double x = std::clamp((r-s)/(c-s), 0., 1.), y = 1-x;
    const double S = y*y*y * (1+x*(3+6*x)), dS = -30*x*x*y*y/(c-s);
    const std::array<double, 2> U{ir6*ir6, -ir6}, F{12*ir*U[0], 6*ir*U[1]};
    const double D = V*(1+2*u) - S;
    const std::array<double, 2> residual{F[0]*D + U[0]*dS, F[1]*D + U[1]*dS};
    const double z0 = V*u*u, z1 = z0*u;
    const double w = h * ((j == 0 || j == 96) ? 1 : j % 2 ? 4 : 2) / 3 * r*r;
    const double g = w*dot(F, F), k = w*dot(F, residual), e = w*r*(F[0]*sumA + F[1]*sumB);
    m00 += g*z0*z0;
    m01 += g*z0*z1;
    m11 += g*z1*z1;
    h0 += k*z0;
    h1 += k*z1;
    d0 += w*r*(residual[0]*sumA + residual[1]*sumB);
    m0 += e*z0;
    m1 += e*z1;
    scale += w*dot(residual, residual);
  }
  if (!(m0 < 0.)) return {};
  // Eliminate c0 through the linear moment condition, then minimize the
  // remaining quadratic in c1.
  const double p = -d0/m0, q = -m1/m0, den = m11 + q*(2*m01 + q*m00);
  if (!(den > 0.)) return {};
  const double c1 = -(h1 + q*h0 + p*(m01 + q*m00))/den, c0 = p + q*c1;
  if (!std::isfinite(c0) || !std::isfinite(c1)) return {};
  // Test positivity of the cubic factor on [0,1] at its endpoints and
  // extrema. The envelope never reverses the sign of the bare LJ force.
  auto positive = [&](double u) { return !(u > 0. && u <= 1.) || 1+u*(2+u*(c0+u*c1)) > 0.; };
  if (!positive(1.)) return {};
  if (c1 == 0.) {
    if (c0 != 0. && !positive(-1/c0)) return {};
  } else if (const double d = c0*c0 - 6*c1; d >= 0.) {
    const double root = -c0 - std::copysign(std::sqrt(d), c0);
    if (!positive(root/(3*c1)) || !positive(2/root)) return {};
  }
  const double r2 = scale + 2*(h0*c0+h1*c1) + c0*(m00*c0 + 2*m01*c1) + m11*c1*c1;
  if (!std::isfinite(r2)) return {};
  const double volume = box[0]*box[1]*box[2];
  // Isotropic independent-neighbor estimate, not a bound on an arbitrary state.
  return {std::sqrt(std::max(0., r2) * 12.566370614359172 / (volume*top.natoms)), c0, c1};
}

}  // namespace acemd
