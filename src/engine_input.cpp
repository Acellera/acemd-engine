#include "engine_input.hpp"

#include <cstdio>
#include <algorithm>
#include <cstring>

#include "log.hpp"

namespace acemd {
namespace {

using Record = ArrayRecord;

class Arrays {
 public:
  explicit Arrays(const ArrayMap& records) : records_(records) {}
  bool has(const std::string& k) const { return records_.count(k) > 0; }
  const Record& get(const std::string& k) const {
    auto it = records_.find(k);
    if (it == records_.end()) fail("engine input: missing '%s'", k.c_str());
    return it->second;
  }
  double num(const std::string& k, double def) const {
    if (!has(k)) return def;
    const Record& r = get(k);
    if (r.size() != 1) fail("engine input: '%s' is not a scalar", k.c_str());
    return r.type == 'f' ? r.f[0] : (double)r.l[0];
  }
  long integer(const std::string& k, long def) const {
    if (!has(k)) return def;
    const Record& r = get(k);
    if (r.type != 'l' || r.size() != 1) fail("engine input: '%s' is not an integer", k.c_str());
    return (long)r.l[0];
  }
  bool flag(const std::string& k, bool def) const { return integer(k, def ? 1 : 0) != 0; }
  std::string str(const std::string& k, const std::string& def = "") const {
    if (!has(k)) return def;
    const Record& r = get(k);
    if (r.type != 's') fail("engine input: '%s' is not a string", k.c_str());
    return r.s;
  }
  // float64 array with `cols` columns (0: any shape)
  const std::vector<double>& f64(const std::string& k, size_t cols = 0) const {
    static const std::vector<double> empty;
    if (!has(k)) return empty;
    const Record& r = get(k);
    if (r.type != 'f') fail("engine input: '%s' is not a float array", k.c_str());
    if (cols && (r.shape.size() != 2 || r.shape[1] != cols)) fail("engine input: '%s' needs %zu columns", k.c_str(), cols);
    return r.f;
  }
  std::vector<int> i32(const std::string& k, size_t cols = 0) const {
    if (!has(k)) return {};
    const Record& r = get(k);
    if (r.type != 'l') fail("engine input: '%s' is not an integer array", k.c_str());
    if (cols && (r.shape.size() != 2 || r.shape[1] != cols)) fail("engine input: '%s' needs %zu columns", k.c_str(), cols);
    return std::vector<int>(r.l.begin(), r.l.end());
  }
  std::vector<Vec3> vec3(const std::string& k) const {
    const std::vector<double>& v = f64(k, 3);
    std::vector<Vec3> out(v.size() / 3);
    for (size_t i = 0; i < out.size(); ++i) out[i] = {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
    return out;
  }
  std::array<double, 3> three(const std::string& k, std::array<double, 3> def = {0, 0, 0}) const {
    if (!has(k)) return def;
    const std::vector<double>& v = f64(k);
    if (v.size() != 3) fail("engine input: '%s' needs 3 values", k.c_str());
    return {v[0], v[1], v[2]};
  }

 private:
  const ArrayMap& records_;
};

void read_system(const Arrays& a, OpenmmSystem& S) {
  Topology& t = S.top;
  t.mass = a.f64("mass");
  t.natoms = (int)t.mass.size();
  const int n = t.natoms;
  if (!n) fail("engine input: no atoms");
  t.charge = a.f64("charge");
  t.ljType = a.i32("lj_type");
  t.nLjTypes = (int)a.integer("lj_ntypes", 0);
  t.ljA = a.f64("lj_a");
  t.ljB = a.f64("lj_b");
  if ((int)t.charge.size() != n || (int)t.ljType.size() != n || t.ljA.size() != (size_t)t.nLjTypes * t.nLjTypes ||
      t.ljB.size() != t.ljA.size())
    fail("engine input: inconsistent nonbonded arrays");

  auto bonds = [&](const char* idx, const char* par, std::vector<Bond>& out) {
    const std::vector<int> b = a.i32(idx, 2);
    const std::vector<double>& p = a.f64(par, 2);
    for (size_t k = 0; k < b.size() / 2; ++k) out.push_back({b[2 * k], b[2 * k + 1], p[2 * k], p[2 * k + 1]});
  };
  bonds("bonds", "bond_params", t.bonds);
  bonds("urey_bradley", "urey_bradley_params", t.ureyBradley);
  {
    const std::vector<int> b = a.i32("angles", 3);
    const std::vector<double>& p = a.f64("angle_params", 2);
    for (size_t k = 0; k < b.size() / 3; ++k) t.angles.push_back({b[3 * k], b[3 * k + 1], b[3 * k + 2], p[2 * k], p[2 * k + 1]});
  }
  {
    const std::vector<int> b = a.i32("torsions", 5);  // i, j, k, l, periodicity
    const std::vector<double>& p = a.f64("torsion_params", 2);
    for (size_t k = 0; k < b.size() / 5; ++k)
      t.dihedrals.push_back({b[5 * k], b[5 * k + 1], b[5 * k + 2], b[5 * k + 3], p[2 * k], p[2 * k + 1], b[5 * k + 4]});
  }
  {
    const std::vector<int> b = a.i32("impropers", 4);
    const std::vector<double>& p = a.f64("improper_params", 2);
    for (size_t k = 0; k < b.size() / 4; ++k)
      t.impropers.push_back({b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3], p[2 * k], p[2 * k + 1]});
  }
  {
    const std::vector<int> c = a.i32("cmap_terms", 9);  // 8 atoms, map
    for (size_t k = 0; k < c.size() / 9; ++k) {
      CmapTerm term;
      for (int i = 0; i < 8; ++i) term.a[i] = c[9 * k + i];
      term.map = c[9 * k + 8];
      t.cmaps.push_back(term);
    }
    const std::vector<int> sizes = a.i32("cmap_sizes");
    const std::vector<double>& v = a.f64("cmap_values");
    size_t off = 0;
    for (int m : sizes) {
      CmapGrid g;
      g.n = m;
      if (off + (size_t)m * m > v.size()) fail("engine input: CMAP values");
      g.v.assign(v.begin() + off, v.begin() + off + (size_t)m * m);
      off += (size_t)m * m;
      t.cmapGrids.push_back(g);
    }
  }
  {
    const std::vector<int> e = a.i32("exclusions", 2);
    t.exclusions.assign(n, {});
    for (size_t k = 0; k < e.size() / 2; ++k) {
      t.exclusions[e[2 * k]].push_back(e[2 * k + 1]);
      t.exclusions[e[2 * k + 1]].push_back(e[2 * k]);
    }
    for (auto& x : t.exclusions) {
      std::sort(x.begin(), x.end());
      x.erase(std::unique(x.begin(), x.end()), x.end());
    }
    const std::vector<int> p = a.i32("pairs14", 2);
    const std::vector<double>& q = a.f64("pairs14_params", 3);  // scee, A14, B14
    for (size_t k = 0; k < p.size() / 2; ++k) {
      t.pairs14.push_back({p[2 * k], p[2 * k + 1], q[3 * k], q[3 * k + 1], q[3 * k + 2]});
    }
  }
  {
    const std::vector<int> v = a.i32("vsites", 5);  // atom, parents, p0, p1, p2
    const std::vector<double>& w = a.f64("vsite_weights", 3);
    for (size_t k = 0; k < v.size() / 5; ++k)
      t.vsites.push_back({v[5 * k], v[5 * k + 1], {v[5 * k + 2], v[5 * k + 3], v[5 * k + 4]}, {w[3 * k], w[3 * k + 1], w[3 * k + 2]}});
  }
  {
    const std::vector<int> c = a.i32("constraints", 2);
    const std::vector<double>& d = a.f64("constraint_distances");
    for (size_t k = 0; k < c.size() / 2; ++k) {
      S.constraints.push_back({(double)c[2 * k], (double)c[2 * k + 1], d[k]});
      t.constrainedPairs.emplace_back(c[2 * k], c[2 * k + 1]);
    }
  }
  t.charmm = a.flag("charmm", false);
  t.dispersionCorrection = (int)a.integer("dispersion_correction", 0);
  S.removeCom = a.flag("remove_com", false);
  S.method = (int)a.integer("nonbonded_method", -1);
  S.cutoff = a.num("cutoff", 9.0);
  S.switchDistance = a.num("switch_distance", 0.0);
  S.ewaldTolerance = a.num("ewald_tolerance", 5e-4);
  S.alpha = a.num("ewald_alpha", 0.0);
  S.rfDielectric = a.num("rf_dielectric", 78.3);
  if (a.has("pme_grid")) {
    const std::vector<int> g = a.i32("pme_grid");
    if (g.size() == 3) S.grid = {g[0], g[1], g[2]};
  }
  S.barostat = a.flag("system_barostat", false);
  S.barostatKind = (int)a.integer("system_barostat_kind", 0);
  S.pressure = a.num("system_barostat_pressure", 1.0);
  const int gbModel = (int)a.integer("gb_model", 0);
  if (gbModel) {
    S.gb = true;
    GbParams& g = S.gbp;
    g.model = gbModel;
    g.alpha = a.num("gb_alpha", 0);
    g.beta = a.num("gb_beta", 0);
    g.gamma = a.num("gb_gamma", 0);
    g.soluteDielectric = a.num("gb_solute_dielectric", 1.0);
    g.solventDielectric = a.num("gb_solvent_dielectric", 78.5);
    g.saEnergy = a.num("gb_surface_energy", 0.0);
    g.probe = a.num("gb_probe", 0.14);
    g.offset = a.num("gb_offset", 0.009);
    g.cutoff = a.num("gb_cutoff", 0.0);
    g.charge = a.f64("gb_charge");
    g.offsetRadius = a.f64("gb_offset_radius");
    g.scaledRadius = a.f64("gb_scaled_radius");
    if ((int)g.charge.size() != n || g.offsetRadius.size() != g.charge.size() || g.scaledRadius.size() != g.charge.size())
      fail("engine input: implicit-solvent parameters");
  }
  for (int a0 : t.ljType)
    if (a0 < 0 || a0 >= t.nLjTypes) fail("engine input: LJ type out of range");
}

void read_config(const Arrays& a, Config& c) {
  c.timestep = a.num("timestep", c.timestep);
  c.run = a.integer("run", 0);
  c.minimize = a.integer("minimize", 0);
  c.temperature = a.num("temperature", c.temperature);
  c.seed = (uint64_t)a.integer("seed", 0);
  c.langevin = a.flag("thermostat", false);
  c.langevintemp = a.num("thermostat_temperature", c.langevintemp);
  c.langevindamping = a.num("thermostat_damping", c.langevindamping);
  c.barostat = a.flag("barostat", false);
  c.barostatpressure = a.num("barostat_pressure", c.barostatpressure);
  c.barostatanisotropic = a.flag("barostat_anisotropic", false);
  c.barostatconstratio = a.flag("barostat_constratio", false);
  c.barostatconstxy = a.flag("barostat_constxy", false);
  c.trajectoryfile = a.str("trajectory_file", c.trajectoryfile);
  c.trajvelocityfile = a.str("trajvelocity_file");
  c.trajforcefile = a.str("trajforce_file");
  c.trajectoryperiod = a.integer("trajectory_period", c.trajectoryperiod);
  c.stepzero = a.flag("stepzero", false);
  c.mixedPrecision = a.flag("mixed_precision", true);
  c.deterministic = a.flag("deterministic", false);
  c.outputDir = a.str("output_dir");
  const std::string mode = a.str("pmemode", "bcc");
  if (mode == "openmm") c.openmmPme = true;
  else if (mode == "prolate") c.bccmesh = false;
  else if (mode != "bcc") fail("pmemode must be bcc, prolate or openmm (got '%s')", mode.c_str());
  c.ljpme = a.flag("ljpme", false);
  c.ljpmetolerance = a.num("ljpme_tolerance", c.ljpmetolerance);
  const auto ljpmeOrder = a.integer("ljpme_order", c.ljpmeorder);
  if (ljpmeOrder != 4 && ljpmeOrder != 5) fail("ljpme_order must be 4 or 5");
  c.ljpmeorder = (int)ljpmeOrder;
  c.bccratio = a.num("bcc_ratio", c.bccratio);
  c.fastmode = a.flag("fastmode", false);
  c.openmmswitch = a.flag("openmm_switch", false);
  c.compactlj = (int)a.integer("compactlj", -1);
  c.pairlistdist = a.num("pairlist_distance", -1.0);
  if (!(c.timestep > 0)) fail("timestep must be positive");
  if (c.trajectoryperiod < 1) fail("trajectoryperiod must be >= 1");
  if (c.barostat && !c.langevin) fail("the barostat requires the thermostat");
  if ((int)c.barostatanisotropic + (int)c.barostatconstratio + (int)c.barostatconstxy > 1)
    fail("only one barostat option can be used");
  if (c.barostat && c.ljpme) fail("LJ-PME with the barostat is not supported");
}

}  // namespace

EngineInput build_engine_input(const ArrayMap& arrays) {
  const Arrays a(arrays);
  EngineInput in;
  read_system(a, in.sys);
  read_config(a, in.cfg);
  const int n = in.sys.top.natoms;
  in.positions = a.vec3("positions");
  if ((int)in.positions.size() != n) fail("engine input: %zu positions for %d atoms", in.positions.size(), n);
  in.velocities = a.vec3("velocities");
  if (!in.velocities.empty() && (int)in.velocities.size() != n) fail("engine input: velocities for %zu atoms", in.velocities.size());
  in.box = a.three("box");
  in.boxTilt = a.three("box_tilt");

  const long nr = a.integer("restraints", 0);
  for (long r = 0; r < nr; ++r) {
    const std::string p = "restraint" + std::to_string(r) + "_";
    RestraintSpec s;
    s.sel = a.str(p + "sel");
    s.atoms = a.i32(p + "atoms");
    const std::vector<int> mode = a.i32(p + "mode");
    if (mode.size() != 3) fail("engine input: restraint %ld axes", r);
    for (int d = 0; d < 3; ++d) s.mode[d] = mode[d];
    s.kind = (int)a.integer(p + "kind", 0);
    s.ref = a.vec3(p + "ref");
    if (s.kind == 0 && s.ref.size() != s.atoms.size()) fail("engine input: restraint %ld reference positions", r);
    s.point = a.three(p + "point");
    s.centerAtoms = a.i32(p + "center_atoms");
    s.centerWeights = a.f64(p + "center_weights");
    if (s.kind == 2 && (s.centerAtoms.empty() || s.centerWeights.size() != s.centerAtoms.size()))
      fail("engine input: restraint %ld centre group", r);
    s.width = a.three(p + "width");
    s.offset = a.three(p + "offset");
    const std::vector<double>& sp = a.f64(p + "setpoints", 2);  // (step, k)
    for (size_t k = 0; k < sp.size() / 2; ++k) s.setpoints.emplace_back((long)sp[2 * k], sp[2 * k + 1]);
    if (s.setpoints.empty()) fail("engine input: restraint %ld has no setpoints", r);
    for (int x : s.atoms)
      if (x < 0 || x >= n) fail("engine input: restraint %ld atom index", r);
    in.restraints.push_back(std::move(s));
  }
  const long nrep = a.integer("repulsions", 0);
  for (long r = 0; r < nrep; ++r) {
    const std::string p = "repulsion" + std::to_string(r) + "_";
    RepulsionSpec s;
    s.sel = a.str(p + "sel");
    s.sel2 = a.str(p + "sel2");
    s.g1 = a.i32(p + "group1");
    s.g2 = a.i32(p + "group2");
    s.body = a.i32(p + "body");
    s.sigma = a.num(p + "sigma", 0);
    s.epsilon = a.num(p + "epsilon", 0);
    if ((int)s.body.size() != n) fail("engine input: repulsion %ld molecules", r);
    in.repulsions.push_back(std::move(s));
  }

  if (a.has("checkpoint_positions")) {
    CheckpointState& c = in.checkpoint;
    in.hasCheckpoint = true;
    c.step = a.integer("checkpoint_step", 0);
    c.seed = (uint64_t)a.integer("checkpoint_seed", 0);
    c.box = a.three("checkpoint_box");
    c.tilt = a.three("checkpoint_tilt");
    c.pos = a.vec3("checkpoint_positions");
    c.vel = a.vec3("checkpoint_velocities");
    const std::vector<int> img = a.i32("checkpoint_images", 4);
    c.images.resize(img.size() / 4);
    for (size_t i = 0; i < c.images.size(); ++i) c.images[i] = {img[4 * i], img[4 * i + 1], img[4 * i + 2], img[4 * i + 3]};
    if ((int)c.pos.size() != n || (int)c.vel.size() != n || (int)c.images.size() != n)
      fail("engine input: restart state has %zu atoms, the system %d", c.pos.size(), n);
  }
  return in;
}

}  // namespace acemd
