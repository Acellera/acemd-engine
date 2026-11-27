#include "prolate.hpp"
#include <cmath>
#include <cstdio>
using namespace acemd;
struct Ctx { const Prolate0* p; double norm; };
// I(t)/t where I(t) = integral_0^t chi, chi = psi0 / integral_{-1}^{1} psi0  (A(t^2) in I = t A(t^2))
static double A_of(double t, const void* v) {
  auto* c = (const Ctx*)v;
  if (t < 1e-6) return (*c->p)(0.0) / c->norm;
  return c->p->integral(0.0, t) / c->norm / t;
}
int main(int argc, char** argv) {
  for (double c : {10.0, 12.02, 14.47}) {
    Prolate0 p(c);
    printf("c=%.2f chi=%.10f psi(0.5)=%.10f psi(1)=%.6e\n", c, p.chi(), p(0.5), p(1.0));
    for (double t : {0.0, 0.3, 0.7, 1.0}) printf("  t=%.1f psi=%.12f\n", t, p(t));
    double norm = p.integral(-1.0, 1.0);
    printf("  chi(1) = psi(1)/norm = %.3e\n", p(1.0) / norm);
    Ctx ctx{&p, norm};
    for (int deg : {6, 8, 10, 12, 14}) {
      double err;
      fit_even(A_of, &ctx, deg, &err);
      printf("  A fit degree %2d: max abs err %.2e\n", deg, err);
    }
  }
}
