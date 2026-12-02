"""ACEMD engine: Python binding of the CUDA molecular dynamics engine (libacemd5.so, C API in src/capi.h).

The engine parses no input formats. Everything it needs is handed to it in memory as named numpy arrays through
ctypes: the force field of an OpenMM System (system_arrays), positions, box, velocities and the run settings
(run_settings). It runs minimization and MD in this process, writes its outputs (output.csv, the trajectory,
restart.chk) to the output directory and sends its log lines to the "acemd" logger. OpenMM is used only to describe
the System; nothing of OpenMM runs during the simulation. Engine errors are raised as RuntimeError.

    from acemd_engine import Engine, system_arrays, run_settings
    records = system_arrays(system)                          # an openmm.System
    records["positions"] = positions_A                       # n x 3, A
    records["box"], records["box_tilt"] = box_diagonal_A, np.zeros(3)
    records["temperature"] = 300.0                           # of the initial velocities
    records.update(run_settings({"run": 250000, "thermostat": True, "thermostattemperature": 300.0}))
    records["output_dir"] = "out"
    engine = Engine(); engine.set(records); engine.initialize(); engine.run()
    positions, velocities, box, tilt, step = engine.state(); engine.close()

tools/check.py is a complete example. The library is $ACEMD_LIBRARY, build/libacemd5.so of this repository, or
libacemd5.so next to this package or on the library path.

Engine options that are not run settings come from the environment:
  ACEMD_PMEMODE=bcc|prolate|openmm   Ewald mesh (default bcc where the box allows it)
  ACEMD_SEED=<int>                   random seed (velocities, thermostat); default: time-based
  ACEMD_LJPME=1                      LJ-PME (experimental)
  ACEMD_COMPACTLJ=0|1                the LJ ramp on/off (default: as the `fastmode` setting)
  ACEMD_BCCRATIO=<x>                 BCC Coulomb cutoff x times the longest box edge; 0: by force budget only
                                     (default: by force budget where its model applies, else 0.070)
  ACEMD_OPENMM_SWITCH=1              OpenMM's LJ switching function instead of CHARMM's (the default)
"""
import ctypes
import logging
import math
import os
import re

import numpy as np

logger = logging.getLogger("acemd")

KJ = 1.0 / 4.184  # kJ -> kcal
VEL_PDB_TO_AKMA = 1.0 / 20.45482706  # A/ps -> A/AKMA time


def library_path():
    """$ACEMD_LIBRARY, else build/libacemd5.so of the repository this package is in, else libacemd5.so next to the
    package or on the library path."""
    import ctypes.util

    lib = os.environ.get("ACEMD_LIBRARY")
    if lib:
        if not os.path.exists(lib):
            raise RuntimeError(f"ACEMD_LIBRARY={lib} does not exist")
        return os.path.abspath(lib)
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "..", "..", "build", "libacemd5.so"), os.path.join(here, "libacemd5.so")):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    found = ctypes.util.find_library("acemd5")
    if found:
        return found
    raise RuntimeError("engine library not found: build it (./build.sh) or set ACEMD_LIBRARY to libacemd5.so")


_LIB = None
_LOG_CALLBACK = None  # kept referenced while the library may call it


def _log_line(line):
    logger.info(line.decode("utf-8", "replace"))


def _library():
    """The engine library with its function signatures, loaded once per process."""
    global _LIB, _LOG_CALLBACK
    if _LIB is not None:
        return _LIB
    path = library_path()
    lib = ctypes.CDLL(path)
    if lib.acemd5_api_version() != 1:
        raise RuntimeError(f"{path}: unsupported engine API version {lib.acemd5_api_version()}")
    vp, cp = ctypes.c_void_p, ctypes.c_char_p
    dp, i64p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)
    lib.acemd5_last_error.restype = cp
    lib.acemd5_create.argtypes, lib.acemd5_create.restype = [ctypes.c_int], vp
    lib.acemd5_set_array.argtypes = [vp, cp, ctypes.c_char, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), vp]
    lib.acemd5_set_string.argtypes = [vp, cp, cp]
    lib.acemd5_initialize.argtypes = [vp]
    lib.acemd5_run.argtypes = [vp]
    lib.acemd5_natoms.argtypes = [vp]
    lib.acemd5_get_state.argtypes = [vp, dp, dp, dp, dp, i64p]
    lib.acemd5_destroy.argtypes = [vp]
    log_type = ctypes.CFUNCTYPE(None, ctypes.c_char_p)
    _LOG_CALLBACK = log_type(_log_line)
    lib.acemd5_set_log_callback.argtypes = [log_type]
    lib.acemd5_set_log_callback(_LOG_CALLBACK)
    _LIB = lib
    logger.info(f"# ACEMD engine: {path}")
    return lib


class Engine:
    """One simulation in the engine library: set the input arrays, initialize, run, read the state."""

    def __init__(self, device=None):
        self._h = None
        self._lib = _library()
        self._h = self._lib.acemd5_create(-1 if device is None else int(device))
        if not self._h:
            self._raise()

    def _raise(self):
        raise RuntimeError(self._lib.acemd5_last_error().decode("utf-8", "replace"))

    def _check(self, status):
        if status != 0:
            self._raise()

    def set(self, records):
        """Named arrays (float64 / int64 numpy arrays or Python numbers) and strings: see src/engine_input.cpp."""
        for name, value in records.items():
            key = name.encode()
            if isinstance(value, str):
                self._check(self._lib.acemd5_set_string(self._h, key, value.encode("utf-8")))
                continue
            a = np.asarray(value)
            if a.dtype.kind == "f":
                a, kind = np.ascontiguousarray(a, dtype=np.float64), b"f"
            elif a.dtype.kind in "biu":
                a, kind = np.ascontiguousarray(a, dtype=np.int64), b"l"
            else:
                raise TypeError(f"engine input '{name}': unsupported type {a.dtype}")
            shape = (ctypes.c_uint64 * max(a.ndim, 1))(*a.shape)
            self._check(self._lib.acemd5_set_array(self._h, key, kind, a.ndim, shape, a.ctypes.data_as(ctypes.c_void_p)))

    def initialize(self):
        self._check(self._lib.acemd5_initialize(self._h))

    def run(self):
        self._check(self._lib.acemd5_run(self._h))

    def state(self):
        """Positions (A, unwrapped), velocities (A/AKMA), box diagonal and tilt (A), step."""
        n = self._lib.acemd5_natoms(self._h)
        if n < 0:
            self._raise()
        pos, vel = np.zeros((n, 3)), np.zeros((n, 3))
        box, tilt, step = np.zeros(3), np.zeros(3), ctypes.c_int64(0)
        dp = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._check(self._lib.acemd5_get_state(self._h, dp(pos), dp(vel), dp(box), dp(tilt), ctypes.byref(step)))
        return pos, vel, box, tilt, step.value

    def close(self):
        if self._h:
            self._lib.acemd5_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def read_engine_checkpoint(path):
    """The engine's restart.chk: step, seed, box diagonal and tilt, wrapped positions (A), velocities (AKMA),
    periodic images. None if the file is not an engine checkpoint."""
    with open(path, "rb") as f:
        if f.read(8) != b"ACEMDCK2":
            return None
        n = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
        step = int(np.frombuffer(f.read(8), dtype=np.int64)[0])
        seed = int(np.frombuffer(f.read(8), dtype=np.int64)[0])
        diag = np.frombuffer(f.read(24), dtype=np.float64).copy()
        pos = np.frombuffer(f.read(24 * n), dtype=np.float64).reshape(n, 3).copy()
        vel = np.frombuffer(f.read(24 * n), dtype=np.float64).reshape(n, 3).copy()
        img = np.frombuffer(f.read(16 * n), dtype=np.int32).reshape(n, 4).copy()
        rest = f.read(24)
        tilt = np.frombuffer(rest, dtype=np.float64).copy() if len(rest) == 24 else np.zeros(3)
    if pos.shape[0] != n or img.shape[0] != n:
        raise RuntimeError(f"{path} is truncated")
    return dict(step=step, seed=seed, box=diag, tilt=tilt, pos=pos, vel=vel, images=img)


# ---------------------------------------------------------------------------------------------- the OpenMM System
def _interpret_gb(values, terms):
    """openmm.app's HCT/OBC1/OBC2 CustomGBForce: model, alpha, beta, gamma, dielectrics, surface term."""
    nospace = lambda e: e.replace(" ", "")

    def param(e, key, default):
        m = re.search(r"(^|;)" + key + r"=([-+0-9.eE]+)", e)
        return float(m.group(2)) if m else default

    g = dict(gb_offset=0.009, gb_solute_dielectric=1.0, gb_solvent_dielectric=78.5, gb_surface_energy=0.0, gb_probe=0.14)
    if len(values) != 2 or "0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r)" not in nospace(values[0]):
        raise RuntimeError("unsupported CustomGBForce (expected openmm.app's HCT/OBC Born integral)")
    b = nospace(values[1])
    g["gb_offset"] = param(b, "offset", 0.009)
    if "tanh(" in b:
        p = b.index("tanh(") + 5
        poly = b[p:b.index(")", p)]
        c = [0.0, 0.0, 0.0, 0.0]
        for m in re.finditer(r"([-+]?[0-9.eE]+)\*psi(\^([23]))?", poly):
            c[int(m.group(3)) if m.group(3) else 1] = float(m.group(1))
        g.update(gb_model=2, gb_alpha=c[1], gb_beta=-c[2], gb_gamma=c[3])
    elif "1/(1/or-I)" in b:
        g["gb_model"] = 1
    else:
        raise RuntimeError(f"unsupported CustomGBForce Born radius expression '{values[1]}'")
    pair = False
    for t0 in terms:
        t = nospace(t0)
        g["gb_solvent_dielectric"] = param(t, "solventDielectric", g["gb_solvent_dielectric"])
        g["gb_solute_dielectric"] = param(t, "soluteDielectric", g["gb_solute_dielectric"])
        if param(t, "kappa", 0.0) != 0.0:
            raise RuntimeError("implicit solvent with salt (kappa) is not supported")
        m = re.search(r"^([0-9.eE]+)\*\(radius\+([0-9.eE]+)\)\^2\*\(radius/B\)\^6", t)
        if m:
            g["gb_surface_energy"], g["gb_probe"] = float(m.group(1)), float(m.group(2))
        elif "charge1*charge2" in t:
            if "f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))" not in t:
                raise RuntimeError(f"unsupported CustomGBForce pair term '{t0}'")
            pair = True
        elif "charge^2/B" not in t:
            raise RuntimeError(f"unsupported CustomGBForce energy term '{t0}'")
    if not pair:
        raise RuntimeError("CustomGBForce without the GB pair term")
    return g


def system_arrays(system):
    """The System's force field in engine units (A, kcal/mol, amu, e, radians) as named arrays.

    Supported: HarmonicBondForce (including Urey-Bradley), HarmonicAngleForce, PeriodicTorsionForce,
    CMAPTorsionForce, CustomTorsionForce with the harmonic improper (k, theta0), NonbondedForce,
    CHARMM tabulated LJ and separate LJ 1-4 terms, CustomGBForce (HCT, OBC1, OBC2) and GBSAOBCForce,
    CMMotionRemover, MonteCarlo barostats, two- and
    three-particle average virtual sites. CustomExternalForce and CustomCentroidBondForce are skipped, not
    converted: the engine takes restraints as records of its own (src/engine_input.hpp), which this binding does not
    build.
    """
    import openmm as mm
    from openmm import unit

    n = system.getNumParticles()
    r = {}
    r["mass"] = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)])
    vs_idx, vs_w = [], []
    for i in range(n):
        if not system.isVirtualSite(i):
            continue
        vs = system.getVirtualSite(i)
        if isinstance(vs, mm.TwoParticleAverageSite):
            k = 2
        elif isinstance(vs, mm.ThreeParticleAverageSite):
            k = 3
        else:
            raise RuntimeError(f"virtual site type {type(vs).__name__} is not supported (two- and three-particle averages are)")
        p = [vs.getParticle(j) for j in range(k)] + [-1] * (3 - k)
        w = [vs.getWeight(j) for j in range(k)] + [0.0] * (3 - k)
        vs_idx.append([i, k] + p)
        vs_w.append(w)
    r["vsites"] = np.array(vs_idx, dtype=np.int64).reshape(-1, 5)
    r["vsite_weights"] = np.array(vs_w, dtype=np.float64).reshape(-1, 3)
    cons = [system.getConstraintParameters(k) for k in range(system.getNumConstraints())]
    r["constraints"] = np.array([[c[0], c[1]] for c in cons], dtype=np.int64).reshape(-1, 2)
    r["constraint_distances"] = np.array([c[2].value_in_unit(unit.nanometer) * 10 for c in cons], dtype=np.float64)

    bond_sets, angles, angle_p, tors, tors_p, imp, imp_p = [], [], [], [], [], [], []
    cmap_terms, cmap_maps = [], []
    nb = custom = gb = None
    remove_com = False
    barostat = None
    gb_values, gb_terms = [], []
    lj14 = {}
    squared_acoef = True
    for f in system.getForces():
        if f.getName() == "IntermolecularRepulsion" or isinstance(f, (mm.CustomExternalForce, mm.CustomCentroidBondForce)):
            continue  # restraints are not read from the System: the engine takes them as records of its own
        if isinstance(f, mm.HarmonicBondForce):
            s = []
            for k in range(f.getNumBonds()):
                i, j, d, kb = f.getBondParameters(k)
                s.append((i, j, 0.5 * kb.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2) * KJ / 100.0,
                          d.value_in_unit(unit.nanometer) * 10))
            bond_sets.append(s)
        elif isinstance(f, mm.HarmonicAngleForce):
            for k in range(f.getNumAngles()):
                i, j, l, a, ka = f.getAngleParameters(k)
                angles.append((i, j, l))
                angle_p.append((0.5 * ka.value_in_unit(unit.kilojoule_per_mole / unit.radian**2) * KJ,
                                a.value_in_unit(unit.radian)))
        elif isinstance(f, mm.PeriodicTorsionForce):
            for k in range(f.getNumTorsions()):
                i, j, l, m, per, ph, kt = f.getTorsionParameters(k)
                tors.append((i, j, l, m, per))
                tors_p.append((kt.value_in_unit(unit.kilojoule_per_mole) * KJ, ph.value_in_unit(unit.radian)))
        elif isinstance(f, mm.CustomBondForce):
            e = f.getEnergyFunction().replace(" ", "")
            if e != "4*epsilon*((sigma/r)^12-(sigma/r)^6)":
                raise RuntimeError(f"unsupported CustomBondForce energy '{f.getEnergyFunction()}'")
            names = [f.getPerBondParameterName(k) for k in range(f.getNumPerBondParameters())]
            if sorted(names) != ["epsilon", "sigma"] or f.getNumGlobalParameters():
                raise RuntimeError("separate 1-4 LJ needs parameters sigma and epsilon")
            si, ei = names.index("sigma"), names.index("epsilon")
            for k in range(f.getNumBonds()):
                i, j, par = f.getBondParameters(k)
                key = (min(i, j), max(i, j))
                if key in lj14:
                    raise RuntimeError(f"more than one LJ 1-4 term for atoms {key}")
                lj14[key] = (float(par[si]) * 10, float(par[ei]) * KJ)
        elif isinstance(f, mm.CustomTorsionForce):
            e = f.getEnergyFunction().replace(" ", "")
            unwrapped = e == "k*(theta-theta0)^2"
            if not unwrapped and "k*dtheta_torus^2" not in e and "k*min(dtheta,2*pi-dtheta)^2" not in e:
                raise RuntimeError(f"unsupported CustomTorsionForce energy '{f.getEnergyFunction()}'")
            names = [f.getPerTorsionParameterName(k) for k in range(f.getNumPerTorsionParameters())]
            if "k" not in names or "theta0" not in names:
                raise RuntimeError("CustomTorsionForce needs parameters k and theta0")
            ik, it = names.index("k"), names.index("theta0")
            for k in range(f.getNumTorsions()):
                i, j, l, m, par = f.getTorsionParameters(k)
                if unwrapped and par[it] != 0:
                    raise RuntimeError("an unwrapped harmonic improper needs theta0=0")
                imp.append((i, j, l, m))
                imp_p.append((par[ik] * KJ, par[it]))
        elif isinstance(f, mm.CMAPTorsionForce):
            for k in range(f.getNumMaps()):
                size, energy = f.getMapParameters(k)
                e = np.array(energy.value_in_unit(unit.kilojoule_per_mole) if hasattr(energy, "value_in_unit") else energy,
                             dtype=np.float64) * KJ
                if size * size != e.size:
                    raise RuntimeError("CMAP map is not square")
                # OpenMM: energy[i + n j] at (phi, psi) = (2 pi i / n, 2 pi j / n); engine: v[i n + j] from -pi
                h = size // 2
                ii, jj = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
                cmap_maps.append(e[(ii + h) % size + size * ((jj + h) % size)].reshape(-1))
            for k in range(f.getNumTorsions()):
                m, a1, a2, a3, a4, b1, b2, b3, b4 = f.getTorsionParameters(k)
                cmap_terms.append((a1, a2, a3, a4, b1, b2, b3, b4, m))
        elif isinstance(f, mm.NonbondedForce):
            if nb is not None:
                raise RuntimeError("more than one NonbondedForce")
            nb = f
        elif isinstance(f, mm.CustomNonbondedForce):
            e = f.getEnergyFunction().replace(" ", "").rstrip(";")
            squared_acoef = e.startswith("(a/r6)^2-b/r6")
            if not squared_acoef and e != "acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6":
                raise RuntimeError(f"unsupported CustomNonbondedForce energy '{f.getEnergyFunction()}'")
            if not squared_acoef and (f.getNumPerParticleParameters() != 1 or
                                      f.getPerParticleParameterName(0) != "type" or f.getNumInteractionGroups()):
                raise RuntimeError("native CHARMM tabulated LJ needs a single type per particle")
            if custom is not None:
                raise RuntimeError("more than one tabulated LJ force")
            custom = f
        elif isinstance(f, mm.CustomGBForce):
            if gb is not None:
                raise RuntimeError("more than one implicit-solvent force")
            if f.getNumTabulatedFunctions():
                raise RuntimeError("implicit solvent with tabulated functions (GBn, GBn2) is not supported; use HCT, OBC1 or OBC2")
            gb = dict(
                gb_cutoff=f.getCutoffDistance().value_in_unit(unit.nanometer) if f.getNonbondedMethod() != mm.CustomGBForce.NoCutoff else 0.0,
                gb_charge=[f.getParticleParameters(i)[0] for i in range(n)],
                gb_offset_radius=[f.getParticleParameters(i)[1] for i in range(n)],
                gb_scaled_radius=[f.getParticleParameters(i)[2] for i in range(n)],
            )
            gb_values = [f.getComputedValueParameters(k)[1] for k in range(f.getNumComputedValues())]
            gb_terms = [f.getEnergyTermParameters(k)[0] for k in range(f.getNumEnergyTerms())]
            gb.update(_interpret_gb(gb_values, gb_terms))
        elif isinstance(f, mm.GBSAOBCForce):  # OBC2
            if gb is not None:
                raise RuntimeError("more than one implicit-solvent force")
            q, orad, srad = [], [], []
            for i in range(n):
                qi, rad, scale = f.getParticleParameters(i)
                o = rad.value_in_unit(unit.nanometer) - 0.009
                q.append(qi.value_in_unit(unit.elementary_charge))
                orad.append(o)
                srad.append(scale * o)
            sa = f.getSurfaceAreaEnergy().value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2)
            gb = dict(gb_model=2, gb_alpha=1.0, gb_beta=0.8, gb_gamma=4.85, gb_solute_dielectric=f.getSoluteDielectric(),
                      gb_solvent_dielectric=f.getSolventDielectric(), gb_surface_energy=4.0 * math.pi * sa, gb_probe=0.14,
                      gb_offset=0.009, gb_charge=q, gb_offset_radius=orad, gb_scaled_radius=srad,
                      gb_cutoff=f.getCutoffDistance().value_in_unit(unit.nanometer) if f.getNonbondedMethod() != mm.GBSAOBCForce.NoCutoff else 0.0)
        elif isinstance(f, mm.CMMotionRemover):
            remove_com = True
        elif isinstance(f, mm.MonteCarloBarostat):
            barostat = (0, f.getDefaultPressure().value_in_unit(unit.bar))
        elif isinstance(f, mm.MonteCarloAnisotropicBarostat):
            barostat = (1, f.getDefaultPressure()[0].value_in_unit(unit.bar))
        elif isinstance(f, mm.MonteCarloMembraneBarostat):
            barostat = (2, f.getDefaultPressure().value_in_unit(unit.bar))
        else:
            raise RuntimeError(f"unsupported force {type(f).__name__} ({f.getName()})")
    if nb is None:
        raise RuntimeError("a NonbondedForce is required")

    # Urey-Bradley terms connect the ends of an angle. CHARMM36 can put
    # them in the same HarmonicBondForce as bonds along the angle sides.
    ends = {tuple(sorted((a[0], a[2]))) for a in angles}
    bonds, ub = [], []
    merged_bonds = custom is not None and not squared_acoef
    if merged_bonds:
        sides = {tuple(sorted((i, j))) for a in angles for i, j in zip(a, a[1:])}
        sides.update(tuple(sorted((i, j))) for i, j, _ in cons)
    for s in bond_sets:
        if merged_bonds:
            for b in s:
                pair = tuple(sorted(b[:2]))
                (ub if pair in ends and pair not in sides else bonds).append(b)
        else:
            is_ub = len(s) > 0 and len(bond_sets) > 1 and all(tuple(sorted(b[:2])) in ends for b in s)
            (ub if is_ub else bonds).extend(s)
    r["bonds"] = np.array([b[:2] for b in bonds], dtype=np.int64).reshape(-1, 2)
    r["bond_params"] = np.array([b[2:] for b in bonds], dtype=np.float64).reshape(-1, 2)
    r["urey_bradley"] = np.array([b[:2] for b in ub], dtype=np.int64).reshape(-1, 2)
    r["urey_bradley_params"] = np.array([b[2:] for b in ub], dtype=np.float64).reshape(-1, 2)
    r["angles"] = np.array(angles, dtype=np.int64).reshape(-1, 3)
    r["angle_params"] = np.array(angle_p, dtype=np.float64).reshape(-1, 2)
    r["torsions"] = np.array(tors, dtype=np.int64).reshape(-1, 5)
    r["torsion_params"] = np.array(tors_p, dtype=np.float64).reshape(-1, 2)
    r["impropers"] = np.array(imp, dtype=np.int64).reshape(-1, 4)
    r["improper_params"] = np.array(imp_p, dtype=np.float64).reshape(-1, 2)
    r["cmap_terms"] = np.array(cmap_terms, dtype=np.int64).reshape(-1, 9)
    r["cmap_sizes"] = np.array([int(round(math.sqrt(m.size))) for m in cmap_maps], dtype=np.int64)
    r["cmap_values"] = np.concatenate(cmap_maps) if cmap_maps else np.zeros(0)

    # NonbondedForce
    q = np.zeros(n)
    sig = np.zeros(n)
    eps = np.zeros(n)
    for i in range(n):
        qi, si, ei = nb.getParticleParameters(i)
        q[i] = qi.value_in_unit(unit.elementary_charge)
        sig[i] = si.value_in_unit(unit.nanometer) * 10
        eps[i] = ei.value_in_unit(unit.kilojoule_per_mole) * KJ
    r["charge"] = q
    r["nonbonded_method"] = int(nb.getNonbondedMethod())
    r["cutoff"] = nb.getCutoffDistance().value_in_unit(unit.nanometer) * 10
    r["switch_distance"] = nb.getSwitchingDistance().value_in_unit(unit.nanometer) * 10 if nb.getUseSwitchingFunction() else 0.0
    r["ewald_tolerance"] = nb.getEwaldErrorTolerance()
    alpha, nx, ny, nz = nb.getPMEParameters()
    r["ewald_alpha"] = alpha.value_in_unit(unit.nanometer**-1) / 10.0
    r["pme_grid"] = np.array([nx, ny, nz], dtype=np.int64)
    r["rf_dielectric"] = nb.getReactionFieldDielectric()
    dispersion = 1 if nb.getUseDispersionCorrection() else 0

    # LJ types: the CustomNonbondedForce tables (CHARMM NBFIX), else distinct (sigma, epsilon) with Lorentz-Berthelot
    if custom is not None:
        types = np.array([int(custom.getParticleParameters(i)[0]) for i in range(n)], dtype=np.int64)
        tables = {}
        for k in range(custom.getNumTabulatedFunctions()):
            xs, ys, vals = custom.getTabulatedFunction(k).getFunctionParameters()
            tables[custom.getTabulatedFunctionName(k)] = (xs, np.array(vals, dtype=np.float64))
        if "acoef" not in tables or "bcoef" not in tables:
            raise RuntimeError("CustomNonbondedForce needs acoef and bcoef")
        nt = tables["acoef"][0]
        a = tables["acoef"][1].reshape(nt, nt).T  # Discrete2DFunction value index x + xsize y
        b = tables["bcoef"][1].reshape(nt, nt).T
        lj_a = (a * a if squared_acoef else a) * KJ * 1e12
        lj_b = b * KJ * 1e6       # kJ/mol nm^6 -> kcal/mol A^6
        if np.any(eps != 0):
            raise RuntimeError("LJ in both NonbondedForce and CustomNonbondedForce is not supported")
        dispersion = 1 if custom.getUseLongRangeCorrection() else 0
        if not squared_acoef:
            if nb.getNonbondedMethod() != mm.NonbondedForce.NoCutoff and custom.getCutoffDistance() != nb.getCutoffDistance():
                raise RuntimeError("Coulomb and tabulated LJ must use the same cutoff")
            r["switch_distance"] = (custom.getSwitchingDistance().value_in_unit(unit.angstrom)
                                    if custom.getUseSwitchingFunction() else 0.0)
            r["openmm_switch"] = 1
    else:
        pairs = np.stack([sig, eps], axis=1)
        uniq, first, inverse = np.unique(pairs, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)  # types numbered in order of first appearance
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        types = rank[inverse.reshape(-1)]
        s, e = uniq[order, 0], uniq[order, 1]
        sm = 0.5 * (s[:, None] + s[None, :])
        em = np.sqrt(e[:, None] * e[None, :])
        s6 = sm**6
        lj_a, lj_b = 4 * em * s6 * s6, 4 * em * s6
        nt = len(s)
    r["lj_type"] = types
    r["lj_ntypes"] = int(nt)
    r["lj_a"] = np.ascontiguousarray(lj_a).reshape(-1)
    r["lj_b"] = np.ascontiguousarray(lj_b).reshape(-1)

    # Exceptions: exclusions; 1-4 pairs (Coulomb as a ratio to q_i q_j, LJ explicit)
    excl, p14, p14p = [], [], []
    for k in range(nb.getNumExceptions()):
        i, j, cp, s_, e_ = nb.getExceptionParameters(k)
        excl.append((i, j))
        cp = cp.value_in_unit(unit.elementary_charge**2)
        sigma = s_.value_in_unit(unit.nanometer) * 10
        epsilon = e_.value_in_unit(unit.kilojoule_per_mole) * KJ
        key = (min(i, j), max(i, j))
        if key in lj14:
            if epsilon != 0.0:
                raise RuntimeError(f"LJ 1-4 term for atoms {key} also appears in the NonbondedForce")
            sigma, epsilon = lj14.pop(key)
        if cp == 0.0 and epsilon == 0.0:
            continue
        qq = q[i] * q[j]
        if cp == 0.0:
            scee = 1e30
        elif qq == 0.0:
            raise RuntimeError(f"exception {i}-{j} has a charge product but the atoms are uncharged")
        else:
            scee = qq / cp
        s6 = sigma ** 6
        p14.append(key)
        p14p.append((scee, 4 * epsilon * s6 * s6, 4 * epsilon * s6))
    if lj14:
        raise RuntimeError("separate LJ 1-4 terms must be Coulomb exceptions")
    if custom is not None and not squared_acoef:
        lj_excluded = {tuple(sorted(custom.getExclusionParticles(k))) for k in range(custom.getNumExclusions())}
        if lj_excluded != {tuple(sorted(pair)) for pair in excl}:
            raise RuntimeError("Coulomb and tabulated LJ must exclude the same pairs")
    r["exclusions"] = np.array(excl, dtype=np.int64).reshape(-1, 2)
    r["pairs14"] = np.array(p14, dtype=np.int64).reshape(-1, 2)
    r["pairs14_params"] = np.array(p14p, dtype=np.float64).reshape(-1, 3)
    r["charmm"] = int(bool(imp or cmap_terms or ub or custom is not None))
    r["dispersion_correction"] = dispersion
    r["remove_com"] = int(remove_com)
    if barostat is not None:
        r["system_barostat"] = 1
        r["system_barostat_kind"], r["system_barostat_pressure"] = barostat
    if gb is not None:
        for k, v in gb.items():
            r[k] = np.asarray(v, dtype=np.float64) if isinstance(v, list) else v
    return r


# ---------------------------------------------------------------------------------------------- run
def run_settings(input_args, platform_kwargs=None):
    """Run settings as engine records. input_args: timestep (fs), run and minimize (steps), thermostat,
    thermostattemperature (K), thermostatdamping (1/ps), barostat and its options, trajectoryfile (.xtc or .dcd),
    trajectoryperiod, stepzero, fastmode. platform_kwargs: precision ("mixed", the default, or "single"),
    deterministic."""
    platform_kwargs = platform_kwargs or {}
    a = input_args
    get = lambda k, d=None: d if a.get(k) is None or a.get(k) == "None" else a.get(k)
    r = dict(
        timestep=float(get("timestep", 4.0)),
        run=int(get("run", 0)),
        minimize=int(get("minimize", 0)),
        thermostat=int(bool(get("thermostat", False))),
        thermostat_temperature=float(get("thermostattemperature", 298.15)),
        thermostat_damping=float(get("thermostatdamping", 1.0)),
        barostat=int(bool(get("barostat", False))),
        barostat_pressure=float(get("barostatpressure", 1.0)),
        barostat_anisotropic=int(bool(get("barostatanisotropic", False))),
        barostat_constratio=int(bool(get("barostatconstratio", False))),
        barostat_constxy=int(bool(get("barostatconstxy", False))),
        trajectory_file=str(get("trajectoryfile", "output.xtc")),
        trajectory_period=int(get("trajectoryperiod", 25000)),
        stepzero=int(bool(get("stepzero", False))),
        fastmode=int(bool(get("fastmode", False))),
    )
    if float(get("slowperiod", 1)) != 1:
        logger.info("# slowperiod > 1 ignored (no multiple time stepping)")
    for key, name in (("trajvelocityfile", "trajvelocity_file"), ("trajforcefile", "trajforce_file")):
        if get(key) is not None:
            r[name] = str(get(key))
    for key in ("trajectory_file", "trajvelocity_file", "trajforce_file"):
        if key in r and not r[key].lower().endswith((".xtc", ".dcd")):
            raise ValueError(f"{key.replace('_', '')} must end in .xtc or .dcd")
    precision = platform_kwargs.get("precision")
    precision = "mixed" if precision is None else str(precision).lower()
    if precision == "double":  # the most precise mode is mixed
        logger.info("# precision double: using mixed (float-float positions)")
        precision = "mixed"
    if precision not in ("single", "mixed"):
        raise ValueError(f"Precision {precision} not supported. Please use 'mixed', 'single' or 'double'")
    r["mixed_precision"] = int(precision == "mixed")
    r["deterministic"] = int(bool(platform_kwargs.get("deterministic")))
    # engine options (environment)
    mode = os.environ.get("ACEMD_PMEMODE")
    if mode:
        if mode.lower() not in ("bcc", "prolate", "openmm"):
            raise ValueError("ACEMD_PMEMODE must be bcc, prolate or openmm")
        r["pmemode"] = mode.lower()
    if os.environ.get("ACEMD_SEED"):
        r["seed"] = int(os.environ["ACEMD_SEED"])
    if os.environ.get("ACEMD_LJPME"):
        r["ljpme"] = int(os.environ["ACEMD_LJPME"] not in ("0", "false", "False"))
    if os.environ.get("ACEMD_COMPACTLJ"):
        r["compactlj"] = int(os.environ["ACEMD_COMPACTLJ"] not in ("0", "false", "False"))
    if os.environ.get("ACEMD_BCCRATIO"):
        r["bcc_ratio"] = float(os.environ["ACEMD_BCCRATIO"])
    if os.environ.get("ACEMD_OPENMM_SWITCH"):
        r["openmm_switch"] = int(os.environ["ACEMD_OPENMM_SWITCH"] not in ("0", "false", "False"))
    return r
