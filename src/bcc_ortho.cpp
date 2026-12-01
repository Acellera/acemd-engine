#include "prolate.hpp"
#include "log.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <stdexcept>
#include <limits>

namespace acemd {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr int M = 2;  // alias shells in each direction
constexpr int B = 8, Q = 64;
using Vec = std::array<double,B>;
using Mat = std::array<Vec,B>;

// Gauss-Legendre integrator in [0,1]. Used only once at startup, never on particles.
struct Quad {
  std::array<double,Q> t,w;
  Quad() {
    for (int i=0;i<Q/2;++i) {
      double x=std::cos(pi*(i+.75)/(Q+.5));
      double delta=0, dp=0;
      do {
        double a=1,b=x;
        for (int j=1;j<Q;++j) {const double c=((2*j+1)*x*b-j*a)/(j+1);a=b;b=c;}
        dp=Q*(a-x*b)/(1-x*x);
        delta=b/dp;
        x-=delta;
      } while (std::fabs(delta)>2e-16);
      t[i]=(1-x)*.5; t[Q-1-i]=(1+x)*.5;
      w[i]=w[Q-1-i]=1/((1-x*x)*dp*dp);
    }
  }
};

double sinc(double x) {return std::fabs(x)<1e-8 ? 1-x*x/6 : std::sin(x)/x;}

template <int N>
auto window_intensity(const Quad& q, const float* c) {
  std::array<double,8*N+N/2+1> wt{};
  for (int a=0;a<Q;++a) {
    const double t=q.t[a], x=2*t-1, r=x*x, z=(1-r)*(1-r), v=c[0];
    const double s=.5*(v-t*(1-t))+z*(c[1]+r*c[3]);
    const double d=x*(.125-.75*v+(.25*v-.125)*r+z*(c[2]+r*c[4]));
    const double m=.5*(s+d), p=.5*(s-d);
    const double w[4]={m,1-t-2*m+p,t+m-2*p,p};
    for (size_t k=0;k<wt.size();++k)
      for (int j=0;j<4;++j) wt[k]+=q.w[a]*w[j]*std::cos((k*2*pi/N)*(j-1-t));
  }
  for (double& x:wt) x*=x;
  return wt;
}

template <bool Reciprocal>
Vec hankel(double x) {
  // Integral P_{2j}(t) cos(xt) dt on [0,1]. Spherical Bessels computed with
  // upward recurrence above order and downward Miller recurrence below order.
  Vec out{};
  if (x<1e-7) {out[0]=1;return out;}
  const double inv = Reciprocal ? 1/x : 0.;
  const double j0=std::sin(x)/x, j1=(j0-std::cos(x))/x;
  if (x>=19) {
    double a=j0,b=j1;
    out[0]=a;
    for (int i=1;i<2*(B-1);++i) {
      const double c=(Reciprocal ? (2*i+1)*inv : (2*i+1)/x)*b-a;
      a=b;b=c;
      if (i&1) out[(i+1)/2]=((i+1)&2)?-b:b;
    }
  } else {
    double a=0,b=1;
    for (int i=45;i>0;--i) {
      if (i<2*B && !(i&1)) out[i/2]=(i&2)?-b:b;
      const double c=(Reciprocal ? (2*i+1)*inv : (2*i+1)/x)*b-a;
      a=b;b=c;
    }
    const double scale=(std::fabs(j0)>std::fabs(j1))?j0/b:j1/a;
    out[0]=j0;
    for (int i=1;i<B;++i) out[i]*=scale;
  }
  return out;
}

void outer(Mat& a, const Vec& u, double scale) {
  for (int i=0;i<B;++i) for (int j=0;j<=i;++j) a[i][j]+=scale*u[i]*u[j];
}
double dot(const Vec& a, const Vec& b) {
  double sum=0;
  for (int i=0;i<B;++i) sum+=a[i]*b[i];
  return sum;
}
Vec mul(const Mat& a, const Vec& b) {
  Vec out{};
  for (int i=0;i<B;++i) for (int j=0;j<B;++j) out[i]+=a[std::max(i,j)][std::min(i,j)]*b[j];
  return out;
}
Vec solve(const Mat& a, int order) {
  // x0=1 (Coulomb tail), sum x=0 (C1), and optionally
  // sum P'_{2i}(1) x_i=0 (C2). Solve only unconstrained degrees of freedom.
  const int m=B-1-order;
  Vec origin{1.,-1.};
  std::array<Vec,B> Z{};
  for (int j=0;j<m;++j) {const int p=j+1+order;Z[j][1]=-1;Z[j][p]=1;}
  if (order==2) {
    origin[1]-=3./7;origin[2]=3./7;
    for (int j=0;j<m;++j) {const int p=j+3;Z[j][2]=(3-p*(2*p+1))/7.;Z[j][1]-=Z[j][2];}
  }
  Vec rhs{}, coeff{};
  Mat L{};
  const Vec g=mul(a,origin);
  for (int i=0;i<m;++i) {
    rhs[i]=-dot(g,Z[i]);
    const Vec az=mul(a,Z[i]);
    for (int j=0;j<=i;++j) {
      double v=dot(az,Z[j]);
      for (int k=0;k<j;++k) v-=L[i][k]*L[j][k];
      if (i==j) {
        if (!(v>0)) throw std::runtime_error("BCC force objective is not positive definite");
        L[i][i]=std::sqrt(v);
      } else L[i][j]=v/L[j][j];
    }
  }
  for (int i=0;i<m;++i) {
    for (int j=0;j<i;++j) rhs[i]-=L[i][j]*rhs[j];
    rhs[i]/=L[i][i];
  }
  for (int i=m-1;i>=0;--i) {
    double v=rhs[i];
    for (int j=i+1;j<m;++j) v-=L[j][i]*coeff[j];
    coeff[i]=v/L[i][i];
    for (int j=0;j<B;++j) origin[j]+=coeff[i]*Z[i][j];
  }
  return origin;
}

// Restricted near basis. Only the radial continuation changes: its transform is
// still expanded exactly in P_0..P_14 and the same objective fits both mesh
// influence parity branches. dA/ds / s = a^2 - 1 - P3(1-s^2)^2, a=P3(0).
// This makes A(1)=1, A'(1)=-1 by construction. The ordinary degree-7 A is
// retained for energy and topology corrections, calculated from its primitive.
struct SquaredNear { Vec leg{}; std::array<double,4> b{}; };
SquaredNear fit_squared_near(const Quad& q,const Mat& M) {
  std::array<Vec,7> basis{};
  for (int i=0;i<Q;++i) {
    const double s=q.t[i],x=s*s,t=1-x;
    std::array<double,2*B> leg{1,s};
    for(int j=1;j+1<2*B;++j) leg[j+1]=((2*j+1)*s*leg[j]-j*leg[j-1])/(j+1);
    double power=1;
    for(int n=0;n<7;++n) {
      double z=q.w[i]*power*(x-t/(2.*(n+1)));
      for(int j=0;j<B;++j) basis[n][j]+=z*(4*j+1)*leg[2*j];
      power*=t;
    }
  }
  const auto poly = [&](const std::array<double,4>& b,std::array<Vec,4>& d) {
    Vec leg{1.};
    for(int k=0;k<B;++k) leg[k]-=basis[0][k];
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) if(i+j) {
      for(int k=0;k<B;++k) {
        leg[k]-=b[i]*b[j]*basis[i+j][k];
        d[i][k]-=2*b[j]*basis[i+j][k];
      }
    }
    return leg;
  };
  auto best=std::numeric_limits<double>::infinity(); SquaredNear out{};
  for (double shift : {0.,-.35,.55,-.48,1.1}) {
    // Geometry-independent starts with different curvature; never use particles.
    std::array<double,4> b{.55+shift,1.33-.6*shift,.12+.7*shift,.74-.24*shift};
    double lambda=1e-4;
    for(int iter=0;iter<85;++iter) {
      std::array<Vec,4> d{};
      const auto leg=poly(b,d), al=mul(M,leg);
      const double now=dot(leg,al);
      if(now<best) { best=now; out={leg,b}; }
      double L[4][4]{}, step[4]{};
      for(int i=0;i<4;++i) {
        const auto ai=mul(M,d[i]);
        step[i]=-dot(al,d[i]);
        for(int j=0;j<=i;++j) {
          double v=dot(ai,d[j]);
          if(i==j)v+=lambda*std::max(v,1.e-22);
          for(int k=0;k<j;++k)v-=L[i][k]*L[j][k];
          L[i][j]=i==j?std::sqrt(std::max(v,1.e-27)):v/L[j][j];
        }
      }
      for(int i=0;i<4;++i) {
        for(int j=0;j<i;++j)step[i]-=L[i][j]*step[j];
        step[i]/=L[i][i];
      }
      for(int i=3;i>=0;--i) {
        for(int j=i+1;j<4;++j)step[i]-=L[j][i]*step[j];
        step[i]/=L[i][i];
      }
      std::array<double,4> candidate=b;
      double sn=0; for(int i=0;i<4;++i){candidate[i]+=step[i];sn+=step[i]*step[i];}
      std::array<Vec,4> junk{};
      const auto u=poly(candidate,junk);
      const double then=dot(u,mul(M,u));
      if (then < now) {
        b=candidate;lambda=std::max(1e-11,lambda*.35);
        if(then<best){best=then;out={u,candidate};}
        if (sn<1.e-20)break;
      } else lambda=std::min(1e10,lambda*6);
    }
  }
  return out;
}

// Regular part of periodic Coulomb Green function for this orthorhombic box.
// Pad Gaussian sums out to 11 standard deviations, not a box-specific table.
double periodic_regular(const std::array<double,3>& box) {
  const double V=box[0]*box[1]*box[2], alpha=5./std::cbrt(V), a2=alpha*alpha;
  double real=0, recip=0;
  const auto loops=[&](bool reciprocal) {
    std::array<double,3> h{};
    std::array<int,3> m{};
    for(int d=0;d<3;++d) {
      h[d]=reciprocal ? pi/(alpha*box[d]) : alpha*box[d];
      m[d]=int(std::ceil(11/h[d]));
    }
    for(int i=-m[0];i<=m[0];++i) for(int j=-m[1];j<=m[1];++j) for(int k=-m[2];k<=m[2];++k) {
      const double x=i*h[0],y=j*h[1],z=k*h[2], t=x*x+y*y+z*z;
      if (t==0 || t>121) continue;
      if (reciprocal) recip+=std::exp(-t)/t;
      else real+=std::erfc(std::sqrt(t))/std::sqrt(t);
    }
  };
  loops(false);loops(true);
  return alpha*(real-2/std::sqrt(pi))+pi/(a2*V)*(recip-1);
}

struct Mode {std::array<Vec,2> c{}; std::array<double,2> norm{};};

template <int N>
EspSplit make_bcc_ortho_impl(const std::array<double,3>& box, double rc, double waterWeight, int order, double targetWater, double roh, double rhh, double squareRmsBudget) {
  if (!(rc>0 && 2*rc<*std::min_element(box.begin(), box.end()) && waterWeight>=0 && waterWeight<=1 &&
        targetWater>=0 && targetWater<=1 &&
        (order==1 || order==2))) throw std::invalid_argument("invalid orthorhombic BCC fit parameters");
  constexpr int H = N/2, D = H+1;
  const auto octant = [](int x, int y, int z) { return (x*D+y)*D+z; };
  const Quad q;
  // Dimensionless C1 moment-exact window trained on a family of analytic
  // solvent structure factors (tools/si_fit_family.py --ratio 2.4). No atomic
  // snapshots; this kernel is evaluated for the actual physical box below.
  constexpr float solventShape[]={.36671100225322f,-.0092870629087298f,.0047363463727301f,.0040502984581905f,.0011180515832606f};
  const auto* shape=solventShape;
  const auto wt=window_intensity<N>(q,shape);
  const double volume=box[0]*box[1]*box[2], gf=4*pi/volume;
  const double steps[3]={2*pi/box[0], 2*pi/box[1], 2*pi/box[2]};
  Mat obj{};
  std::vector<Mode> modes(D*D*D);
  const bool cubic = N>32 && box[0]==box[1] && box[1]==box[2];
  const auto accumulate = [&](int first, int last, Mat& objective) {
    for(int x=first;x<last;++x) for(int y=0;y<=H;++y) for(int z=0;z<=H;++z) {
      if (cubic && (x>y || y>z)) continue;
      auto& mode=modes[octant(x,y,z)];
      const int permutations = !cubic || x==z ? 1 : (x==y || y==z ? 3 : 6);
      const double mult=permutations*(x>0&&x<H?2:1)*(y>0&&y<H?2:1)*(z>0&&z<H?2:1);
      double src[2]={}, dst[2]={};
      for(int i=-M;i<=M;++i) for(int j=-M;j<=M;++j) for(int k=-M;k<=M;++k) {
        const int u=x+N*i,v=y+N*j,w=z+N*k;
        const double a=u*steps[0], b=v*steps[1], c=w*steps[2], k2=a*a+b*b+c*c;
        if (k2==0) continue;
        const double kr=std::sqrt(k2);
        const double swc=1-(4./3)*sinc(kr*roh)+(1./3)*sinc(kr*rhh);
        const double source=(1-waterWeight)+waterWeight*swc;
        const double target=(1-targetWater)+targetWater*swc;
        const double p=wt[std::abs(u)]*wt[std::abs(v)]*wt[std::abs(w)];
        const int branch=(i+j+k)&1;
        auto J=hankel<(N>32)>(kr*rc);
        for(double& t:J) t*=gf/k2;
        outer(objective,J,mult*source*target*k2);
        src[branch]+=p*source;dst[branch]+=p*target*k2;
        for (int d=0;d<B;++d) mode.c[branch][d]+=p*source*target*k2*J[d];
      }
      for (int i=0;i<2;++i) {
        const double d=src[i]*dst[i];
        if ((x||y||z) && d>1.e-24) {
          mode.norm[i]=1/d;
          outer(objective,mode.c[i],-mult*mode.norm[i]);
        }
      }
      if (cubic) {
        modes[octant(x,z,y)] = mode;
        modes[octant(y,x,z)] = mode;
        modes[octant(y,z,x)] = mode;
        modes[octant(z,x,y)] = mode;
        modes[octant(z,y,x)] = mode;
      }
    }
  };
  if constexpr (N == 64) {
    // The octant slices write disjoint modes. Reduce the objectives in a
    // fixed order so the fit does not depend on host thread scheduling.
    constexpr int slabs = 8;
    std::array<Mat,slabs> objectives{};
    std::array<std::future<void>,slabs-1> workers;
    const auto fit_slab = [&](int i) { accumulate(i*D/slabs, (i+1)*D/slabs, objectives[i]); };
    for (int i=1;i<slabs;++i) workers[i-1]=std::async(std::launch::async, fit_slab, i);
    fit_slab(0);
    for (auto& worker:workers) worker.get();
    for (const Mat& slab:objectives)
      for (int i=0;i<B;++i) for (int j=0;j<=i;++j) obj[i][j]+=slab[i][j];
  } else {
    accumulate(0,D,obj);
  }
  auto leg=solve(obj,order);
  std::array<double,4> squared{};
  const char* restricted=std::getenv("ACEMD_BCC_COMPOSED_NEAR");
  bool square=false;
  const bool trySquare = restricted ? std::atoi(restricted)==1 : squareRmsBudget>0.;
  if (order==1 && trySquare) {
    const auto trial=fit_squared_near(q,obj);
    const double ref=std::sqrt(std::max(0.,dot(leg,mul(obj,leg))));
    const double fit=std::sqrt(std::max(0.,dot(trial.leg,mul(obj,trial.leg))));
    // The automatic mode may not cause a change to the chosen radius, or
    // admit an underlying setup that the stock RMS budget would reject.
    const bool admits = restricted ? true : ref<=squareRmsBudget && fit<=squareRmsBudget;
    if(admits && fit>0 && fit<=1.35*ref) {leg=trial.leg;squared=trial.b;square=true;}
    log_printf("# BCC squared near: model %.7g / %.7g A^-2, %s\n",fit,ref,square?"enabled":"fallback");
  }
  // Convert integral of Legendre breakup (coefficient of A) by DCT.
  EspSplit e;
  e.A.resize(B);
  if(square)e.bccNearSquare.assign(squared.begin(),squared.end());
  for(int i=0;i<B;++i) {
    const double theta=pi*(i+.5)/B, t=std::sqrt((1+std::cos(theta))*.5);
    std::array<double,2*B> P{1,t};
    for (int j=1;j+1<2*B;++j) P[j+1]=((2*j+1)*t*P[j]-j*P[j-1])/(j+1);
    double sum=leg[0];
    for (int j=1;j<B;++j) sum+=leg[j]*(P[2*j+1]-P[2*j-1])/(t*(4*j+1));
    for(int j=0;j<B;++j) e.A[j]+=sum*std::cos(j*theta)*(j?1.:.5)/B;
  }
  e.rc=rc; e.bcc=true; e.bccBox=box; e.bccN=N; e.P=4;
  e.bccSI.assign(shape,shape+5);
  prepare_bcc_split(e,B-1);
  e.bccInfluence.resize(N*N*D);
  e.bccMinus.resize(N*N*D);
  for (int i=0;i<N;++i) for (int j=0;j<N;++j) for (int k=0;k<=H;++k) {
    const Mode& m=modes[octant(std::min(i,N-i),std::min(j,N-j),k)];
    const int idx=(i*N+j)*D+k;
    e.bccInfluence[idx]=float(dot(m.c[0],leg)*m.norm[0]);
    e.bccMinus[idx]=float(dot(m.c[1],leg)*m.norm[1]);
  }
  // Infinite-frequency phase average converges rapidly for the C1 assignment.
  // Nyquist reflection swaps the two branches for odd numbers of wrapped axes,
  // so use the same symmetry as the solver's blend when computing the diagonal.
  std::array<double,N> even{}, odd{};
  for (int x=0;x<N;++x) for (int i=-8;i<=8;++i) {
    const int k=(x<=H?x:x-N)+N*i;
    ((i&1)?odd:even)[x]+=wt[std::abs(k)];
  }
  double diagonal=0;
  for (int x=0;x<N;++x) for (int y=0;y<N;++y) for (int z=0;z<=H;++z) {
    const int idx=(x*N+y)*D+z;
    double a=e.bccInfluence[idx],b=e.bccMinus[idx];
    if (z==0 || z==H) {
      const int m=(((N-x)%N)*N+(N-y)%N)*D+z;
      const bool swap=((x==H)+(y==H)+(z==H))&1;
      a=.5*(a+(swap?e.bccMinus[m]:e.bccInfluence[m]));
      b=.5*(b+(swap?e.bccInfluence[m]:e.bccMinus[m]));
    }
    const double E=even[x]*even[y]+odd[x]*odd[y], O=even[x]*odd[y]+odd[x]*even[y];
    diagonal+=(a*(E*even[z]+O*odd[z])+b*(E*odd[z]+O*even[z]))*(z>0&&z<H?2:1);
  }
  for(int i=0;i<Q;++i) {
    const double t=q.t[i];
    e.nearMean+=q.w[i]*(t-2*t*t*cheb_eval(e.A,t*t));
  }
  e.nearMean*=gf*rc*rc;
  e.meshSelfOffset=.5*(e.farAtZero+periodic_regular(box)+e.nearMean-diagonal);
  e.bccPairForceRms=std::sqrt(std::max(0.,dot(leg,mul(obj,leg))));
  log_printf("# BCC fit: h %g %g %g, Rc %g A, C%d split, per-pair model %.7g A^-2, mesh self %.6g A^-1\n",
              box[0]/N,box[1]/N,box[2]/N,rc,order,e.bccPairForceRms,e.meshSelfOffset);
  return e;
}
}  // namespace

EspSplit make_bcc_ortho(const std::array<double,3>& box, double rc, double waterWeight, int order,
                        double targetWater, double roh, double rhh, double squareRmsBudget, int bccN) {
  switch (bccN) {
    case 32: return make_bcc_ortho_impl<32>(box, rc, waterWeight, order, targetWater, roh, rhh, squareRmsBudget);
    case 48: return make_bcc_ortho_impl<48>(box, rc, waterWeight, order, targetWater, roh, rhh, squareRmsBudget);
    case 64: return make_bcc_ortho_impl<64>(box, rc, waterWeight, order, targetWater, roh, rhh, squareRmsBudget);
    default: throw std::invalid_argument("BCC lattice must have 32, 48, or 64 points per axis");
  }
}
}  // namespace acemd
