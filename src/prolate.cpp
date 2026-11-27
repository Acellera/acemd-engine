#include "prolate.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace acemd {
namespace {

// Legendre P_0..P_n at t
void legendre(double t, int n, std::vector<double>& p) {
  p.assign(n + 1, 0.0);
  p[0] = 1.0;
  if (n >= 1) p[1] = t;
  for (int k = 1; k < n; ++k) p[k + 1] = ((2 * k + 1) * t * p[k] - k * p[k - 1]) / (k + 1);
}

// Number of eigenvalues of the symmetric tridiagonal (d, e) below x (Sturm sequence)
int sturm_count(const std::vector<double>& d, const std::vector<double>& e, double x) {
  int count = 0;
  double q = 1.0;
  for (size_t i = 0; i < d.size(); ++i) {
    q = d[i] - x - (i ? e[i - 1] * e[i - 1] / q : 0.0);
    if (q == 0.0) q = 1e-300;
    if (q < 0.0) ++count;
  }
  return count;
}

}  // namespace

Prolate0::Prolate0(double c) : c_(c) {
  // Even part of the prolate operator in the normalised Legendre basis, k = 0, 2, 4, ...
  // -((1 - t^2) psi')' + c^2 t^2 psi = chi psi
  const int n = std::max(40, (int)(1.5 * c) + 40);
  std::vector<double> d(n), e(n - 1);
  for (int i = 0; i < n; ++i) {
    const double k = 2.0 * i;
    d[i] = k * (k + 1) + c * c * (2 * k * k + 2 * k - 1) / ((2 * k - 1) * (2 * k + 3));
    if (i + 1 < n) e[i] = c * c * (k + 1) * (k + 2) / ((2 * k + 3) * std::sqrt((2 * k + 1) * (2 * k + 5)));
  }
  // smallest eigenvalue by bisection
  double lo = d[0] - 2 * std::fabs(e[0]) - 1.0, hi = d[0] + 1.0;
  for (int i = 0; i < n; ++i) lo = std::min(lo, d[i] - (i ? std::fabs(e[i - 1]) : 0) - (i + 1 < n ? std::fabs(e[i]) : 0));
  while (sturm_count(d, e, hi) < 1) hi = hi * 2 + 1;
  for (int it = 0; it < 200; ++it) {
    double mid = 0.5 * (lo + hi);
    (sturm_count(d, e, mid) >= 1 ? hi : lo) = mid;
  }
  chi_ = 0.5 * (lo + hi);
  // eigenvector by inverse iteration (tridiagonal solve with a tiny shift)
  std::vector<double> v(n, 1.0), w(n), cp(n), dp(n);
  const double shift = chi_ - 1e-10 * std::max(1.0, std::fabs(chi_));
  for (int it = 0; it < 6; ++it) {
    // solve (T - shift) w = v (Thomas algorithm)
    double b0 = d[0] - shift;
    cp[0] = (n > 1 ? e[0] : 0.0) / b0;
    dp[0] = v[0] / b0;
    for (int i = 1; i < n; ++i) {
      double b = d[i] - shift - e[i - 1] * cp[i - 1];
      cp[i] = (i + 1 < n ? e[i] : 0.0) / b;
      dp[i] = (v[i] - e[i - 1] * dp[i - 1]) / b;
    }
    w[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; --i) w[i] = dp[i] - cp[i] * w[i + 1];
    double norm = 0.0;
    for (double x : w) norm += x * x;
    norm = std::sqrt(norm);
    for (int i = 0; i < n; ++i) v[i] = w[i] / norm;
  }
  // back to plain Legendre coefficients; scale so psi(0) = 1
  a_.resize(n);
  for (int i = 0; i < n; ++i) a_[i] = v[i] * std::sqrt((4.0 * i + 1) / 2.0);
  double p0 = 0.0;
  std::vector<double> p;
  legendre(0.0, 2 * n, p);
  for (int i = 0; i < n; ++i) p0 += a_[i] * p[2 * i];
  for (double& x : a_) x /= p0;
}

double Prolate0::operator()(double t) const {
  std::vector<double> p;
  legendre(t, 2 * (int)a_.size(), p);
  double s = 0.0;
  for (size_t i = 0; i < a_.size(); ++i) s += a_[i] * p[2 * i];
  return s;
}

double Prolate0::integral(double a, double b) const {
  // integral of P_k from a to b: [P_{k+1} - P_{k-1}] / (2k + 1), and of P_0: b - a
  const int n = 2 * (int)a_.size() + 1;
  std::vector<double> pa, pb;
  legendre(a, n, pa);
  legendre(b, n, pb);
  double s = a_[0] * (b - a);
  for (size_t i = 1; i < a_.size(); ++i) {
    const int k = 2 * (int)i;
    s += a_[i] * ((pb[k + 1] - pb[k - 1]) - (pa[k + 1] - pa[k - 1])) / (2 * k + 1);
  }
  return s;
}

double cheb_eval(const std::vector<double>& c, double x) {
  // Clenshaw for sum c_k T_k(u), u = 2x - 1
  const double u = 2.0 * x - 1.0;
  double b1 = 0.0, b2 = 0.0;
  for (int k = (int)c.size() - 1; k >= 1; --k) {
    double b0 = 2.0 * u * b1 - b2 + c[k];
    b2 = b1;
    b1 = b0;
  }
  return u * b1 - b2 + c[0];
}

std::vector<double> cheb_to_power(const std::vector<double>& c) {
  const int n = (int)c.size();
  std::vector<double> out(n, 0.0), t0(n, 0.0), t1(n, 0.0);
  t0[0] = 1.0;
  if (n > 1) t1[1] = 1.0;
  for (int k = 0; k < n; ++k) {
    const std::vector<double>& tk = k == 0 ? t0 : t1;
    for (int i = 0; i < n; ++i) out[i] += c[k] * tk[i];
    if (k >= 1 && k + 1 < n) {  // T_{k+1} = 2u T_k - T_{k-1}
      std::vector<double> tn(n, 0.0);
      for (int i = 0; i + 1 < n; ++i) tn[i + 1] += 2.0 * t1[i];
      for (int i = 0; i < n; ++i) tn[i] -= t0[i];
      t0 = t1;
      t1 = tn;
    }
  }
  return out;
}

std::vector<double> fit_even(double (*f)(double, const void*), const void* ctx, int degree, double* maxErr) {
  // least squares in the Chebyshev basis T_k(2x - 1), x = t^2, by modified Gram-Schmidt QR
  const int m = 4 * (degree + 1) + 40;
  const int nc = degree + 1;
  std::vector<std::vector<double>> Q(nc, std::vector<double>(m));
  std::vector<double> y(m);
  for (int j = 0; j < m; ++j) {
    double x = 0.5 * (1.0 - std::cos(M_PI * (j + 0.5) / m));
    y[j] = f(std::sqrt(x), ctx);
    double u = 2.0 * x - 1.0, t0 = 1.0, t1 = u;
    for (int k = 0; k < nc; ++k) {
      Q[k][j] = k == 0 ? 1.0 : (k == 1 ? u : 2.0 * u * t1 - t0);
      if (k >= 2) { t0 = t1; t1 = Q[k][j]; }
    }
  }
  std::vector<double> R(nc * nc, 0.0);
  for (int k = 0; k < nc; ++k) {
    for (int i = 0; i < k; ++i) {
      double d = 0.0;
      for (int j = 0; j < m; ++j) d += Q[i][j] * Q[k][j];
      R[i * nc + k] = d;
      for (int j = 0; j < m; ++j) Q[k][j] -= d * Q[i][j];
    }
    double nrm = 0.0;
    for (int j = 0; j < m; ++j) nrm += Q[k][j] * Q[k][j];
    nrm = std::sqrt(nrm);
    R[k * nc + k] = nrm;
    for (int j = 0; j < m; ++j) Q[k][j] /= nrm;
  }
  std::vector<double> qy(nc), c(nc);
  for (int k = 0; k < nc; ++k) {
    double d = 0.0;
    for (int j = 0; j < m; ++j) d += Q[k][j] * y[j];
    qy[k] = d;
  }
  for (int i = nc - 1; i >= 0; --i) {
    double s = qy[i];
    for (int k = i + 1; k < nc; ++k) s -= R[i * nc + k] * c[k];
    c[i] = s / R[i * nc + i];
  }
  if (maxErr) {
    double e = 0.0;
    for (int j = 0; j <= 4000; ++j) {
      double t = j / 4000.0;
      e = std::max(e, std::fabs(cheb_eval(c, t * t) - f(t, ctx)));
    }
    *maxErr = e;
  }
  return c;
}

namespace {
struct ACtx { const Prolate0* p; double norm; };
double a_of_t(double t, const void* v) {  // I(t) / t
  auto* c = (const ACtx*)v;
  return t < 1e-7 ? 1.0 / c->norm : c->p->integral(0.0, t) / c->norm / t;
}
double psi_of_y(double y, const void* v) { return (*(const Prolate0*)v)(y); }
double chi_at_1(double c) {
  Prolate0 p(c);
  return p(1.0) / p.integral(-1.0, 1.0);
}
}  // namespace

EspSplit make_esp_split(double rc, double eps, int degree) {
  EspSplit e;
  e.rc = rc;
  e.eps = eps;
  double lo = 1.0, hi = 60.0;  // chi(1) decreases with c
  for (int it = 0; it < 60; ++it) {
    double mid = 0.5 * (lo + hi);
    (chi_at_1(mid) > eps ? lo : hi) = mid;
  }
  e.cs = 0.5 * (lo + hi);
  Prolate0 p(e.cs);
  ACtx ctx{&p, p.integral(-1.0, 1.0)};
  e.A = fit_even(a_of_t, &ctx, degree);
  e.A0 = cheb_eval(e.A, 0.0);
  // derivative of the Chebyshev series in u = 2x - 1, times du/dx = 2
  const int n = (int)e.A.size();
  std::vector<double> d(n + 1, 0.0);
  for (int k = n - 1; k >= 1; --k) d[k - 1] = d[k + 1] + 2.0 * k * e.A[k];
  d[0] *= 0.5;
  e.dA.assign(d.begin(), d.begin() + (n - 1));
  for (double& x : e.dA) x *= 2.0;
  e.psi = fit_even(psi_of_y, &p, 16);  // k-space kernel: fixed 17 coefficients
  return e;
}

void prepare_bcc_split(EspSplit& e, int degree) {
  if (std::fabs(cheb_eval(e.A, 1.)-0.5)>1.e-10) throw std::invalid_argument("bad BCC split endpoint");
  e.A0 = cheb_eval(e.A, 0.0); e.farAtZero = 2.0/e.rc*e.A0;
  std::vector<double> d(degree+2,0.);
  for(int k=degree;k>=1;--k) d[k-1]=d[k+1]+2.0*k*e.A[k];
  d[0]*=0.5;
  e.dA.assign(d.begin(),d.begin()+degree);
  for(double& z:e.dA) z*=2.;
  if(std::fabs(cheb_eval(e.dA,1.)+0.25)>1.e-10) throw std::invalid_argument("bad BCC split derivative endpoint");
}

void make_esp_window(EspSplit& e, int P, double cw) {
  e.P = P;
  e.cw = cw;
  Prolate0 p(cw);
  e.winNorm = 1.0 / (0.5 * P * p.integral(-1.0, 1.0));
  e.win = fit_even(psi_of_y, &p, 7);
  if (e.bcc) e.win[0] -= cheb_eval(e.win, 1.0);  // compact C0 window at grid-support boundary
  const int n = (int)e.win.size();
  std::vector<double> d(n + 1, 0.0);
  for (int k = n - 1; k >= 1; --k) d[k - 1] = d[k + 1] + 2.0 * k * e.win[k];
  d[0] *= 0.5;
  e.dwin.assign(d.begin(), d.begin() + (n - 1));
  for (double& x : e.dwin) x *= 2.0;  // d/dx with x = y^2 (Chebyshev variable 2x - 1)
}

double esp_window_ft(const EspSplit& e, double w) {
  // Gauss-Legendre on [-P/2, P/2] of phi(t) cos(w t) (phi even)
  static std::vector<double> xs, ws;
  if (xs.empty()) {
    const int n = 200;
    for (int i = 1; i <= n; ++i) {
      double x = std::cos(M_PI * (i - 0.25) / (n + 0.5));
      for (int it = 0; it < 100; ++it) {
        double p0 = 1.0, p1 = x;
        for (int k = 2; k <= n; ++k) { double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
        double dp = n * (x * p1 - p0) / (x * x - 1.0);
        double dx = p1 / dp;
        x -= dx;
        if (std::fabs(dx) < 1e-15) break;
      }
      double p0 = 1.0, p1 = x;
      for (int k = 2; k <= n; ++k) { double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
      double dp = n * (x * p1 - p0) / (x * x - 1.0);
      xs.push_back(x);
      ws.push_back(2.0 / ((1.0 - x * x) * dp * dp));
    }
  }
  const double half = 0.5 * e.P;
  double s = 0.0;
  for (size_t i = 0; i < xs.size(); ++i) {
    const double t = half * xs[i], y = xs[i];
    s += ws[i] * half * e.winNorm * cheb_eval(e.win, y * y) * std::cos(w * t);
  }
  return s;
}

}  // namespace acemd
