#pragma once

namespace acemd {
namespace direct_ewald {

constexpr float kTwoOverRootPi = 1.1283791671f;
constexpr double kMaxArgument = 4.5;

// A rational approximation of exp(a*a)*erfc(a) on [0, 4.5]. The fit weights
// the error relative to erfcx(a) + 2*a/sqrt(pi), the full force factor.
__host__ __device__ inline float scaled_erfc(float a) {
  float p=fmaf(1.3883787225e-5f,a,.058358922621f);
  p=fmaf(p,a,.35312298819f);
  p=fmaf(p,a,.84969102213f);
  p=fmaf(p,a,1.f);
  float q=fmaf(.10394620077f,a,.62113332941f);
  q=fmaf(q,a,1.5851426254f);
  q=fmaf(q,a,1.9780698367f);
  q=fmaf(q,a,1.f);
  return p/q;
}

}  // namespace direct_ewald
}  // namespace acemd
