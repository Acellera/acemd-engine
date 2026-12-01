#pragma once
#include <array>
#include <string>
#include <vector>

namespace acemd {

// Zeroth prolate spheroidal wave function psi_0^c on [-1, 1] (Slepian), from its Legendre
// expansion: the coefficients are the eigenvector of the smallest eigenvalue of the symmetric
// tridiagonal matrix of the prolate differential operator in the normalised even-Legendre basis.
// Used for the ESP Ewald split and spreading window (Ewald summation with prolates).
class Prolate0 {
 public:
  explicit Prolate0(double c);
  double c() const { return c_; }
  double chi() const { return chi_; }            // eigenvalue of the prolate ODE
  double operator()(double t) const;             // psi_0(t), scaled so psi_0(0) = 1
  double integral(double a, double b) const;     // integral of psi_0 from a to b (same scaling)

 private:
  double c_, chi_;
  std::vector<double> a_;  // Legendre coefficients of P_0, P_2, P_4, ... (psi_0 is even)
};

// Least-squares fit of f(t), t in [0, 1], by a polynomial in x = t^2 of the given degree,
// in the Chebyshev basis T_k(2x - 1) (Chebyshev nodes, QR, double precision). Returns the
// Chebyshev coefficients and, if maxErr is given, the largest absolute error on a fine grid.
std::vector<double> fit_even(double (*f)(double, const void*), const void* ctx, int degree,
                             double* maxErr = nullptr);
// sum_k c_k T_k(2x - 1)
double cheb_eval(const std::vector<double>& c, double x);
// The same polynomial as power-series coefficients in u = 2x - 1 (for Horner evaluation on the GPU).
std::vector<double> cheb_to_power(const std::vector<double>& c);

// ESP Ewald split (Ewald summation with prolates): chi(t) = psi_0^cs(t) / integral_{-1}^{1} psi_0^cs,
// with cs chosen so that chi(1) = eps. With t = r/rc, x = t^2 and I(t) = integral_0^t chi = t A(x):
//   direct-space kernel   L(r) = 1/r - (2/rc) A(x)   (r < rc; zero beyond)
//   smooth part           S(r) = (2/rc) A(x)          (r < rc), 1/r beyond
//   self energy           -(A(0)/rc) sum q^2
//   mesh kernel           (4 pi / k^2) psi_0^cs(k rc / cs) / psi_0^cs(0)   (k rc <= cs; zero beyond)
// A and dA = dA/dx are Chebyshev series in x on [0, 1]; psi in y^2 with y = k rc / cs on [0, 1].

// The local polynomial, reciprocal kernel description, and independent mesh window.
struct EspSplit {
  double rc = 0, eps = 0, cs = 0, A0 = 0;
  std::vector<double> A, dA, psi;
  bool bcc = false;
  std::array<double,3> bccBox{};  // the box the profile was made for
  int bccN = 0;  // common dimension for cubic fits
  std::array<int,3> bccGrid{};
  std::vector<float> bccInfluence, bccMinus, bccSI;

  // Composed near split (bcc_ortho.cpp): f(x) = a^2-1 - P3(1-x)^2, x=(r/R)^2.
  std::vector<double> bccNearSquare;
  double farAtZero = 0, meshSelfOffset = 0;  // meshSelfOffset: mean mesh diagonal correction (per q^2)
  // BCC: 4 pi/V int_0^rc (1/r - F) r^2 dr, the neutralising background per Q^2. Not applied to the energy: OpenMM
  // omits it (matched the gaps of charged vacuum models exactly, 7c5fac0).
  double nearMean = 0;
  double bccPairForceRms = 0;  // fit's model RMS pair force (per q^2), for the automatic cutoff
  // Mesh window (0 = use B-splines): phi(t) = winNorm psi_0^cw(2t/P), |t| <= P/2 grid units;
  // win and dwin = d psi/d(y^2) are Chebyshev series in y^2, y = 2t/P.
  int P = 0;
  double cw = 0, winNorm = 0;
  std::vector<double> win, dwin;
};
EspSplit make_esp_split(double rc, double eps, int degree = 12);
void prepare_bcc_split(EspSplit& e, int degree);
EspSplit make_bcc_ortho(const std::array<double,3>& box, double rc, double waterWeight, int order, double targetWater = 0., double roh = .9572, double rhh = 1.5139006545273224, double squareRmsBudget = 0.,
                       const std::array<int,3>& grid = {32,32,32});
// Add a P-point prolate spreading window with bandwidth cw to the split.
void make_esp_window(EspSplit& e, int P, double cw);
// Fourier transform of the window, phihat(w) = integral phi(t) cos(w t) dt (phihat(0) = 1).
double esp_window_ft(const EspSplit& e, double w);

}  // namespace acemd
