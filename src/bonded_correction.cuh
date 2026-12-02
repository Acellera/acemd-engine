#pragma once
#include "nonbonded.hpp"

namespace acemd {

template <int N>
__device__ __forceinline__ float correction_horner(const float (&c)[N], float y) {
  float s = c[N - 1];
#pragma unroll
  for (int k = N - 2; k >= 0; --k) s = fmaf(s, y, c[k]);
  return s;
}

template <bool ShortCoulomb, typename Params>
__device__ __forceinline__ void correction_bcc(const Params& k, float4 q, float r2, float ir, float ir2,
                                               float& el, float& dw) {
      if (ShortCoulomb && r2 >= k.ec2) {
        // Beyond the short split the far kernel approximates 1/r. The usual
        // exclusion/1-4 correction is just c(s-1)/r, with the full LJ cutoff.
        el = q.x * (q.y - 1.f) * ir;
        dw = -el * ir2;
      } else {
        el = q.x * (q.y * ir - correction_horner(k.espA, r2));
        dw = -q.x * (q.y * ir * ir2 + correction_horner(k.espDA, r2));
      }
 }

template <bool E, typename Params>
__device__ __forceinline__ void correction_lj(const Params& k, float r2, float ir2, float& lx, float& ly, float2& te) {
  float ir6 = ir2 * ir2 * ir2, ir12 = ir6 * ir6;
  float sw = 1.0f, dsdr = 0.0f;
  if (k.switching && !k.swPoly && r2 >= k.corrSw2) {
    float d = k.corrRc2 - r2;
    sw = d * d * (k.corrRc2 + 2.0f * r2 - 3.0f * k.corrSw2) * k.corrIds;
    dsdr = 12.0f * d * (k.corrSw2 - r2) * k.corrIds;
  }
  lx = ir12 * (dsdr - 12.0f * ir2 * sw);
  ly = ir6 * (6.0f * sw * ir2 - dsdr);
  if (E) te = make_float2(ir12 * sw, -ir6 * sw);
}

// Sparse BCC corrections, with the same potential split and original 1-4 cutoff.
__device__ __forceinline__ float3 accumulate_bcc(const BccCorrectionsView& v, int i, Box box,
                                                 const float4* pos) {
  const float4 pi = pos[i];
  float3 f = make_float3(0.f, 0.f, 0.f);
  for (int k = v.start[i], end = v.end[i]; k < end; ++k) {
    const float3 dr = min_image(sub(pos[v.atom[k]], pi), box);
    const float r2 = dot(dr, dr);
    if (r2 >= v.coeff.corrRc2) continue;
    const float4 q = v.param[k];
    const float ir = rsqrtf(r2), ir2 = ir * ir;
    float el, dw;
    correction_bcc<true>(v.coeff, q, r2, ir, ir2, el, dw);
    if (q.z != 0.f || q.w != 0.f) {
      float lx, ly;
      float2 te;
      correction_lj<false>(v.coeff, r2, ir2, lx, ly, te);
      dw += q.z * lx + q.w * ly;
    }
    f.x += dw * dr.x; f.y += dw * dr.y; f.z += dw * dr.z;
  }
  return f;
}

}  // namespace acemd
