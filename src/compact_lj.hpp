#pragma once

#include "topology.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace acemd {

constexpr double kLJOriginalSwitch = 7.5, kLJOriginalCut = 9.;
constexpr float kLJCompactSwitch = 8.125f, kLJCompactCut = 8.375f;
constexpr double kLJCompactBudget = 0.015;  // screened absolute RMS increment, kcal/mol/A

// The CHARMM switch S=(1-u)^2(1+2u) has u=(r^2-rs^2)/(rc^2-rs^2).
// The change in integral r^-4*S is zero when rs+rc is unchanged: integrate
// by parts, and use integral rs..rc of r^-3*S' = -8/(rs+rc)^3.
// Thus the r^-6 term's zero Fourier coefficient is unchanged for every pair.
// The r^-12 term is approximated, too. Screen both terms before opting in.
inline double compact_lj_estimated_rms_moments(const Topology& top, const std::array<double, 3>& box,
                                                double xx, double xy, double yy) {
  std::vector<int> count(top.nLjTypes, 0);
  for (auto t : top.ljType) ++count[t];
  double sum = 0.;
  for (int i = 0; i < top.nLjTypes; ++i) {
    for (int j = 0; j < top.nLjTypes; ++j) {
      const double pairs = double(count[i]) * (count[j] - (i == j));  // ordered pairs
      if (pairs <= 0) continue;
      const size_t t = size_t(i) * top.nLjTypes + j;
      const double A = top.ljA[t], B = top.ljB[t];
      if ((A != 0. || B != 0.) && !(A > 0. && B > 0. && A < 15625. * B))  // 0 < sigma < 5 A
        return std::numeric_limits<double>::infinity();
      sum += pairs * (xx*A*A + 2*xy*A*B + yy*B*B);
    }
  }
  // Isotropic, uncorrelated-neighbor model; a parameter/density screen, not
  // an error bound for arbitrary coordinates. Exclusions are overcounted.
  return std::sqrt(12.566370614359172 * sum / (box[0]*box[1]*box[2]*top.natoms));
}

inline double compact_lj_estimated_rms(const Topology& top,const std::array<double,3>& box) {
  // Simpson quadrature, split at all switch knots; see tools/compact_lj_check.py.
  return compact_lj_estimated_rms_moments(top,box,2.5295644131668797e-20,-7.8613321005323808e-15,2.469537046514373e-9);
}

constexpr float kLJSharedSwitch = 7.4610f, kLJSharedCut = 8.200f;

// Choose one shared conservative radial force ramp for the ordinary LJ terms:
// phi=(1-u)(1+alpha*u), where u=(r^2-a^2)/(b^2-a^2) between a and b.
// Fix alpha from the (homogeneous-mixture) zero Fourier coefficient of the
// energy difference, using sums of the topology's ordinary pair coefficients.
// This is not a fit to positions, trajectory observations or external forces.
inline float shared_lj_alpha(const Topology& top, const std::array<double,3>& box,
                             double a, double b, double r0, double r1, double& estimatedRms) {
  using LD = long double;
  auto coeff = [&](int n) {
    auto I=[](LD lo,LD hi,int p){ return (std::pow(hi,p+1)-std::pow(lo,p+1))/(p+1); };
    const LD a2=LD(a)*a,D=LD(b)*b-a2,r02=LD(r0)*r0,D0=LD(r1)*r1-r02;
    const LD W[]={I(a,b,2-n),I(a,b,4-n),I(a,b,6-n)};
    const LD t0=W[0],t1=(W[1]-a2*W[0])/D,t2=(W[2]-2*a2*W[1]+a2*a2*W[0])/(D*D);
    const LD Q[]={I(r0,r1,2-n),I(r0,r1,4-n),I(r0,r1,6-n),I(r0,r1,8-n)};
    const LD s2=(Q[2]-2*r02*Q[1]+r02*r02*Q[0])/(D0*D0),
             s3=(Q[3]-3*r02*Q[2]+3*r02*r02*Q[1]-r02*r02*r02*Q[0])/(D0*D0*D0);
    // Integrate r^3*(-dU/dr) and use integration by parts. Below
    // min(a,r0) both derivatives are identical, even as r approaches zero.
    const LD R=std::min(a,r0);
    const LD target=3*(I(R,r0,2-n)+Q[0]-3*s2+2*s3)+std::pow(R,3-n);
    const LD known=n*(I(R,a,2-n)+t0-t1);
    return std::array<LD,2>{target-known,n*(t1-t2)};
  };
  std::vector<double> count(top.nLjTypes,0.);
  for(auto i:top.ljType) ++count[i];
  LD aTotal=0.,bTotal=0.;
  for(int i=0;i<top.nLjTypes;++i) for(int j=0;j<top.nLjTypes;++j) {
    const auto m=size_t(i)*top.nLjTypes+j;
    const double n=count[i]*(count[j]-(i==j));
    aTotal+=n*top.ljA[m];bTotal+=n*top.ljB[m];
  }
  for(int i=0;i<top.natoms;++i) for(int j:top.exclusions[i]) {
    const auto m=size_t(top.ljType[i])*top.nLjTypes+top.ljType[j];
    aTotal-=top.ljA[m];bTotal-=top.ljB[m];
  }
  const auto A=coeff(12), B=coeff(6);
  const LD den=B[1]*bTotal-A[1]*aTotal;
  estimatedRms=std::numeric_limits<double>::infinity();
  if (!(den>0.)) return 0.f;
  const double alpha=double((B[0]*bTotal-A[0]*aTotal)/den);
  if (!(std::isfinite(alpha) && alpha>-1. && std::isfinite(float(alpha)) && float(alpha)>-1.f)) return 0.f;
  const double a2=a*a,D=b*b-a2,r02=r0*r0,D0=r1*r1-r02;
  auto basis = [&](double r,int n) {
    const double u=std::clamp((r*r-a2)/D,0.,1.), v=std::clamp((r*r-r02)/D0,0.,1.);
    const double p=std::pow(r,-n), sign=n==12?1.:-1.;
    return -sign*p*((n/r)*((1-u)*(1+u*alpha)-(1-v)*(1-v)*(1+2*v))-12*r*v*(1-v)/D0);
  };
  double knots[]={a,b,r0,r1};
  std::sort(knots,knots+4);
  double aa=0.,ab=0.,bb=0.;
  for(int k=0;k<3;++k) if(knots[k+1]>knots[k]) for(int j=0;j<=64;++j) {
    const double h=(knots[k+1]-knots[k])/64, r=knots[k]+h*j;
    const double w=r*r*h*(j==0||j==64?1:j%2?4:2)/3;
    const double x=basis(r,12),y=basis(r,6);
    aa+=w*x*x;ab+=w*x*y;bb+=w*y*y;
  }
  estimatedRms=compact_lj_estimated_rms_moments(top,box,aa,ab,bb);
  return float(alpha);
}

}  // namespace acemd
