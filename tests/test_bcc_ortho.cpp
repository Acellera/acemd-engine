// Build from the repository root:
// c++ -std=c++17 -O3 -Isrc tests/test_bcc_ortho.cpp src/{prolate,bcc_ortho}.cpp -o /tmp/test_bcc_ortho
#include "prolate.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>

using namespace acemd;
namespace {
void test_boundaries(const EspSplit& e, int order) {
  assert(e.bcc && e.bccN==32 && e.P==4);
  assert(std::abs(cheb_eval(e.A,1)-.5)<1.e-11);
  assert(std::abs(cheb_eval(e.dA,1)+.25)<1.e-11);
  if (order==2) {
    double dd=0;
    for (size_t j=1;j<e.dA.size();++j) dd+=e.dA[j]*2*j*j;
    assert(std::abs(dd-.375)<1.e-11);
  }
}
}
int main() {
  // Swapping two axes should only permute the influence modes.
  auto a=make_bcc_ortho({76,70,64},6.3,.84,2);
  auto b=make_bcc_ortho({70,76,64},6.3,.84,2);
  test_boundaries(a,2);
  test_boundaries(b,2);
  assert(std::abs(a.bccPairForceRms-b.bccPairForceRms)<1.e-12);
  assert(std::abs(a.meshSelfOffset-b.meshSelfOffset)<1.e-10);
  assert(std::abs(a.nearMean-b.nearMean)<1.e-12);
  for (int x=0;x<32;++x) for(int y=0;y<32;++y) for(int z=0;z<=16;++z) {
    int u=(x*32+y)*17+z, v=(y*32+x)*17+z;
    assert(std::abs(a.bccInfluence[u]-b.bccInfluence[v])<2.e-8);
    assert(std::abs(a.bccMinus[u]-b.bccMinus[v])<2.e-8);
  }

  // With pure independent charges, dilation of the physical geometry and
  // cutoff leaves the near polynomial unchanged and scales Green by 1/s.
  auto u=make_bcc_ortho({76,70,64},6.3,0.,1);
  auto v=make_bcc_ortho({91.2,84.,76.8},7.56,0.,1);
  assert(std::abs(u.bccPairForceRms-v.bccPairForceRms*1.2*1.2)<1.e-12);
  // the self offset (~5e-8) is a near-cancelling sum whose truncated phase average converges to ~5e-10 with the
  // solvent-fitted window: a constant energy of ~1e-3 kcal/mol for 15,000 waters, no forces
  assert(std::abs(u.meshSelfOffset-1.2*v.meshSelfOffset)<1.e-9);
  assert(std::abs(u.nearMean-1.2*v.nearMean)<1.e-12);
  for (size_t i=0;i<u.bccInfluence.size();++i) {
    assert(std::abs(u.bccInfluence[i]-1.2*v.bccInfluence[i])<2.e-8);
    assert(std::abs(u.bccMinus[i]-1.2*v.bccMinus[i])<2.e-8);
  }
  std::puts("Orthorhombic BCC regression tests passed");
}
