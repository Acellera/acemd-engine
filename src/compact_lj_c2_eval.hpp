#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace acemd::c2_eval {

struct Params {
  float origin, slope;
  std::array<float,4> poly;
  double maxError;  // absolute error of the normalized force multiplier
};

namespace detail {

constexpr int binom(int n, int k) {
  int z = 1;
  for (int j=0; j<k; ++j) z=z*(n-j)/(j+1);
  return z;
}

struct Range {
  double lo, hi;
  double absmax() const { return std::max(std::abs(lo),std::abs(hi)); }
};

// Transform p(l+h*t) to the Bernstein basis on 0 <= t <= 1. Its value
// is a convex combination of the Bernstein coefficients. The padded
// bounds cover host double roundoff in this degree <= 4 transform: l,h
// are dyadic, all binomials are small exact integers, and the total
// absolute contribution of each input coefficient is at most 1.
template<size_t N>
Range bernstein(const std::array<double,N>& p, double l, double h) {
  static_assert(N<=5);
  std::array<double,N> q{}, lp{}, hp{};
  lp[0]=hp[0]=1.;
  for (size_t i=1; i<N; ++i) { lp[i]=lp[i-1]*l; hp[i]=hp[i-1]*h; }
  double mass=1.;
  for (size_t i=0; i<N; ++i) {
    mass+=std::abs(p[i]);
    for (size_t j=0; j<=i; ++j) q[j]+=p[i]*binom(i,j)*lp[i-j]*hp[j];
  }
  Range bound{p[0]+mass,p[0]-mass};
  for (size_t i=0; i<N; ++i) {
    double b=0.;
    for (size_t j=0; j<=i; ++j) b+=q[j]*binom(i,j)/binom(N-1,j);
    bound.lo=std::min(bound.lo,b);
    bound.hi=std::max(bound.hi,b);
  }
  const double pad=1e-12*mass;
  return {bound.lo-pad,bound.hi+pad};
}

}  // namespace detail

// Stock C2 force multiplier: (1-u)^2 * (1+2u+c*u^2+e*u^3).
// Certify the same polynomial in v=1-u, evaluated with rounded coefficients
// and FMA. a,b are the inner/outer inverse-square knots, not radii. The
// bounded parameter domain keeps setup operations finite, leaves ample range
// for the radial powers in the switch region, and makes all FP64 padding
// below conservative. Rejection is ordinary; the caller then uses stock C2.
inline bool make_params(double a, double b, double c, double e, Params& result) {
  using detail::bernstein;
  constexpr double unit=0x1p-24;       // FP32 round-to-nearest relative bound
  constexpr double ftz=0x1p-126;       // absolute addend for a flushed FP32 result
  constexpr double budget=5e-5;
  if (!(b>=0x1p-16 && a<=0x1p16 && a>b && std::abs(c)<=512. && std::abs(e)<=512.)) return false;
  const double d=a-b, m=1./d, i=-b/d;
  if (!(m<=0x1p32 && -i<=0x1p16)) return false;

  const std::array<double,4> z{3+c+e,-2-2*c-3*e,c+3*e,-e};
  Params p{float(i),float(m),{0.f,float(z[1]),float(z[2]),float(z[3])},0.};
  p.poly[0]=1.f-((p.poly[3]+p.poly[2])+p.poly[1]);
  const auto [k0,k1,k2,k3]=p.poly;
  for (float k : p.poly) if (k!=0.f && !std::isnormal(k)) return false;
  if (std::fma(std::fma(std::fma(k3,1.f,k2),1.f,k1),1.f,k0)!=1.f) return false;

  // An affine difference takes its largest magnitude at a knot. Saturation
  // is non-expansive, and monotonicity extends the endpoint bounds outwards.
  // At b we separately bound the remaining switch weight (quadratic zero).
  const double left=std::fma(double(p.slope),b,double(p.origin));
  const double right=std::fma(double(p.slope),a,double(p.origin))-1.;
  const double pad=1e-10; // also covers reciprocal-squared knot roundoff
  const double outer=std::max(0.,left)+unit+ftz+pad;
  const double dv=std::max(std::abs(left),std::abs(right))+unit+ftz+pad;
  // Includes slopes/products at the knots, whose magnitudes are <= 2^16+2.
  // Values y < b/2 have v=0 even after FP32 and FTZ.
  if (!(dv<4e-6 && std::fma(double(p.slope),b*.5,double(p.origin))<-.25)) return false;

  const std::array<double,4> rounded{k0,k1,k2,k3}, delta{k0-z[0],k1-z[1],k2-z[2],k3-z[3]};
  const std::array<double,2> tail2{k2,k3};
  const std::array<double,3> tail1{k1,k2,k3};
  const std::array<double,5> deriv{0.,2*z[0],3*z[1],4*z[2],5*z[3]};
  constexpr int pieces=16;
  constexpr double h=1./pieces;
  constexpr double coefPad=5e-12; // absolute FP64 error making the coefficients
  double coeffError=0., cubicMax=0., phiMax=0., lipschitz=0.;
  for (int j=0; j<pieces; ++j) {
    const double l=j*h, r=l+h, r2=r*r;
    const auto b0=bernstein(rounded,l,h);
    const double e2=unit*bernstein(tail2,l,h).absmax()+ftz;
    const double e1=r*e2+unit*(bernstein(tail1,l,h).absmax()+r*e2)+ftz;
    const double e0=r*e1+unit*(b0.absmax()+r*e1)+ftz;
    const double ec=bernstein(delta,l,h).absmax()+coefPad;
    if (!(b0.lo>std::max(ec,e0))) return false;
    cubicMax=std::max(cubicMax,b0.hi+e0);
    phiMax=std::max(phiMax,r2*(b0.hi+e0));
    coeffError=std::max(coeffError,r2*(ec+e0));
    lipschitz=std::max(lipschitz,bernstein(deriv,l,h).absmax()+20*coefPad);
  }
  // In (y^2*v)^2*P(v), two earlier multiplies get squared, then two
  // further multiplies round: use a conservative 7u for the six terms.
  // FTZ terms normalized by y^4 are negligible for y >= b/2 >= 2^-17;
  // 2^-40 also bounds their propagation through the finite cubic here.
  p.maxError=lipschitz*dv+coeffError+7*unit*phiMax+0x1p-40;
  if (!(p.maxError<budget && cubicMax*outer*outer+0x1p-40<4e-11)) return false;
  result=p;
  return true;
}

}  // namespace acemd::c2_eval
