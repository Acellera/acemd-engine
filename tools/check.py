#!/usr/bin/env python3
"""Check a build of the engine: is the physics still right, and how fast is it?  (AGENTS.md: the rule and its limits)

    python tools/check.py                           # TYK2, DHFR and BACE: every check, 2.5 to 5 minutes per system
    python tools/check.py --quick                   # TYK2 only, shorter runs: about 2 minutes
    python tools/check.py --baseline /path/to/main/build/libacemd5.so   # also the speed against another build
    python tools/check.py --speed-only --baseline ...   # the speed alone, while iterating (not for a pull request)
    python tools/check.py --systems tyk2,dhfr_ortho --device 1 --out check.json

Needs one NVIDIA GPU, the engine library (build/libacemd5.so or $ACEMD_LIBRARY) and a Python environment with
OpenMM 8.6 on CUDA, numpy and scipy. It prints one line per check with PASS or FAIL, writes the numbers to a JSON
file and exits with 1 if a check fails.

The System and state of each test are read from inputs/<name>.system.xml.gz and .state.xml.gz, written with OpenMM
from the prmtop and PDB files there (tests/test_force_accuracy.py: PME, 9 A cutoff, LJ switched from 7.5 A, bonds to
hydrogen constrained, rigid water, non-water hydrogens 4.032 amu; the state has the positions with the constraints
applied and velocities at 300 K). The systems are dhfr, dhfr_ortho, tyk2, bace and apoa1. The reference is
OpenMM running that same System in double precision with a PME error tolerance of 1e-6. Each limit is a measurement
of OpenMM with its default PME (tolerance 5e-4), made here with the same procedure, or a fixed number:

  energy    step-0 potential energy within 1e-3 (relative) of the reference; bond, angle and dihedral terms within
            0.05 kcal/mol
  force     step-0 relative RMS force error, components along the constraints removed (tests/test_force_accuracy.py),
            no larger than OpenMM's default PME
  applied   the force the integrator applies over 12 NVE steps at 4 fs, from the positions it writes at every step
            (m (x[n+1] - 2 x[n] + x[n-1]) / dt^2, summed over each constrained group, weights sin^2(pi n / 12)),
            against the reference at those positions; no larger than OpenMM's default PME from the same state. It
            sees what a step-0 force cannot: multiple time stepping, stale lists, anything between kernel and integrator
  NVT       mean temperature within 1 K of 300 K
  NVE       energy drift within 0.02 kcal/mol/atom/ns and fluctuation within 0.002 kcal/mol/atom, at 4 fs and at 2 fs
  settings  the same limits for other run settings: 200 steps of minimization (must lower the energy; then the step-0
            energy and force checks at the minimized positions), and NVE at 1 fs, at 4 fs with skins of 1 and 2 A, and
            at a time step (1.5 to 3.9 fs) and skin (1 to 2 A) drawn at random for each run (--seed repeats a draw)
  speed     ns/day in NVT, single precision, at 4 fs with the default skin and at the off-grid time step and skin,
            from the engine's own clock over the output intervals of a run of about 10 s after its first interval
            (start-up and warm-up are not counted); with --openmm-speed also OpenMM single precision on the same GPU,
            for reference. No limit: it is what you are improving. With --baseline the two builds are timed
            alternately on this GPU and the output ends with a table of the gain per system and run setting: it is
            the only fair way to tell whether a change is faster, and the table goes into the pull request.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    """System, positions (A), box and velocities (the engine's units) of a test system, from inputs/*.xml.gz
    (tests/test_force_accuracy.py)."""
    system, x, box, v = tfa.load(name)
    return system, np.asarray(x.value_in_unit(u.angstrom)), box, np.asarray(v.value_in_unit(u.nanometer / u.picosecond)) * AKMA


def cutoff(system):
    return next(f.getCutoffDistance().value_in_unit(u.angstrom) for f in system.getForces()
                if isinstance(f, mm.NonbondedForce))


def off_grid(seed):
    """A time step and a pair-list skin drawn away from the values the other checks use: a choice the engine makes
    must not depend on run settings having particular values (AGENTS.md)."""
    rng = np.random.default_rng(seed)
    dt = skin = None
    while dt is None or dt == round(dt):
        dt = round(float(rng.uniform(1.5, 3.9)), 1)
    while skin is None or skin == 1.5:
        skin = round(float(rng.uniform(1.0, 2.0)), 2)
    return dt, skin


T = 300.0
WINDOW = 12
ACCEL = 4.184e-4  # 1 kcal/mol/A per amu, in A/fs^2
AKMA = 0.4888821  # nm/ps -> A per AKMA time unit (the engine's velocities)
LIMITS = {"energy": 1e-3, "bonded": 0.05, "temperature": 1.0, "drift": 0.02, "fluctuation": 0.002}


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--systems", default=None, help="comma-separated: dhfr, dhfr_ortho, tyk2, bace, apoa1")
    ap.add_argument("--quick", action="store_true", help="TYK2 only, shorter runs")
    ap.add_argument("--baseline", help="another build's libacemd5.so: time it against this build on this GPU")
    ap.add_argument("--device", default=None, help="CUDA device index")
    ap.add_argument("--out", default="check.json")
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--speed-only", action="store_true", help="time only, no physics checks (not for a pull request)")
    ap.add_argument("--openmm-speed", action="store_true", help="also time OpenMM on this GPU, for reference")
    ap.add_argument("--seed", type=int, default=None, help="seed of the off-grid time step and skin (default: random)")
    ap.add_argument("--speed-worker", nargs=5, metavar=("SYSTEM", "STEPS", "PRECISION", "DT", "SKIN"),
                    help=argparse.SUPPRESS)
    return ap.parse_args()


args = parse()
args.out = os.path.abspath(args.out)  # before the change to the repository's directory
if args.baseline:
    args.baseline = os.path.abspath(args.baseline)
if args.device is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "tests")]

import numpy as np  # noqa: E402
import openmm as mm  # noqa: E402
import openmm.unit as u  # noqa: E402
import test_force_accuracy as tfa  # noqa: E402
from acemd_engine import Engine, run_settings, system_arrays  # noqa: E402

KC = u.kilocalorie_per_mole / u.angstrom
SECONDS = {}  # wall time per phase of the current system, and the engine's set-up and run times
_last = [0.0]


def mark(name=None):
    """Add the wall time since the previous mark to SECONDS[name] (no name: start the clock)."""
    now = time.perf_counter()
    if name:
        SECONDS[name] = SECONDS.get(name, 0.0) + now - _last[0]
    _last[0] = now


# -- OpenMM -----------------------------------------------------------------------------------------------------------
def openmm_context(system, precision, tol=None, integrator=None):
    s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    if tol is not None:
        for f in s.getForces():
            if isinstance(f, mm.NonbondedForce):
                f.setEwaldErrorTolerance(tol)
    for i, f in enumerate(s.getForces()):
        f.setForceGroup(i)
    return s, mm.Context(s, integrator or mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CUDA"),
                         {"Precision": precision})


def forces_at(ctx, frames_A):
    out = []
    for x in frames_A:
        ctx.setPositions(x * 0.1)
        out.append(ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(KC))
    return np.array(out)


def energy_terms(system, ctx):
    names = {"HarmonicBondForce": "Bond", "HarmonicAngleForce": "Angle", "PeriodicTorsionForce": "Dihedral"}
    out = {}
    for i, f in enumerate(system.getForces()):
        if type(f).__name__ in names:
            e = ctx.getState(getEnergy=True, groups={i}).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
            out[names[type(f).__name__]] = out.get(names[type(f).__name__], 0.0) + e
    out["Potential"] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
    return out


# -- the engine -------------------------------------------------------------------------------------------------------
def engine_run(system, x_A, box, work, settings, precision="mixed", velocities=None, skin=None):
    import logging
    os.makedirs(work, exist_ok=True)
    r = system_arrays(system)
    r["positions"] = np.asarray(x_A, dtype=np.float64)
    edges = np.array([[float(c) * 10 for c in v.value_in_unit(u.nanometer)] for v in box])
    r["box"], r["box_tilt"] = np.array([edges[0][0], edges[1][1], edges[2][2]]), np.array([edges[1][0], edges[2][0], edges[2][1]])
    r["temperature"] = T
    if velocities is not None:
        r["velocities"] = np.asarray(velocities, dtype=np.float64)
    r.update(run_settings({"thermostattemperature": T, "thermostatdamping": 1.0, **settings}, {"precision": precision}))
    if skin is not None:
        r["pairlist_distance"] = cutoff(system) + skin
    r["output_dir"] = work
    lines = []

    class Collect(logging.Handler):
        def emit(self, rec):
            lines.append(rec.getMessage())

    h = Collect()
    logging.getLogger("acemd").addHandler(h)
    e = Engine()
    try:
        t0 = time.perf_counter()
        e.set(r)
        e.initialize()
        t1 = time.perf_counter()
        e.run()
        SECONDS["engine set-up"] = SECONDS.get("engine set-up", 0.0) + t1 - t0
        SECONDS["engine run"] = SECONDS.get("engine run", 0.0) + time.perf_counter() - t1
        state = e.state()
    finally:
        e.close()
        logging.getLogger("acemd").removeHandler(h)
    return state, lines


def read_csv(work):
    import csv

    def num(v):
        try:
            return float(v)
        except ValueError:
            return None
    rows = list(csv.DictReader(open(os.path.join(work, "output.csv"))))
    return [{k.strip(): num(v) for k, v in r.items() if num(v) is not None} for r in rows]


def read_dcd(path):
    """CHARMM/NAMD DCD: frames x atoms x 3, A."""
    data = open(path, "rb").read()
    pos, frames = 0, []

    def rec():
        nonlocal pos
        n = int(np.frombuffer(data, np.int32, 1, pos)[0])
        b = data[pos + 4:pos + 4 + n]
        pos += n + 8
        return b
    has_cell = np.frombuffer(rec(), np.int32, 20)[10] != 0
    rec()
    natom = int(np.frombuffer(rec(), np.int32, 1)[0])
    while pos < len(data):
        if has_cell:
            rec()
        frames.append(np.stack([np.frombuffer(rec(), np.float32, natom) for _ in range(3)], 1))
    return np.array(frames, dtype=np.float64)


# -- the applied force ------------------------------------------------------------------------------------------------
def constraint_groups(system):
    n = system.getNumParticles()
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in range(system.getNumConstraints()):
        i, j, _ = system.getConstraintParameters(k)
        parent[find(i)] = find(j)
    return np.unique(np.array([find(i) for i in range(n)]), return_inverse=True)[1]


def by_group(v, g):
    out = np.zeros((g.max() + 1, 3))
    np.add.at(out, g, v)
    return out


def applied_error(frames, forces, mass, group, L, dt_fs):
    """frames: WINDOW + 1 consecutive steps (A); forces: the reference at frames[1:-1]."""
    n = len(frames) - 1
    w = np.sin(np.pi * np.arange(1, n) / n) ** 2
    moves = np.diff(frames, axis=0)
    moves -= L * np.round(moves / L)
    applied = by_group(mass[:, None] * np.tensordot(w, moves[1:] - moves[:-1], 1) / (dt_fs ** 2 * ACCEL), group)
    ref = by_group(np.tensordot(w, forces, 1), group)
    return float(np.sqrt(((applied - ref) ** 2).sum() / (ref ** 2).sum()))


def drift(rows, natoms, dt_fs):
    t = np.array([r["Step"] for r in rows])[1:] * dt_fs * 1e-6  # ns
    e = np.array([r["Total"] for r in rows])[1:]
    a, b = np.polyfit(t, e, 1)
    return a / natoms, float((e - (a * t + b)).std() / natoms)


# -- speed ------------------------------------------------------------------------------------------------------------
INTERVALS = 8  # output intervals per speed run; the first (warm-up, graph capture) is not counted


def speed_worker(system, steps, precision, dt, skin):
    """NVT; ns/day from the engine's own clock over the output intervals after the first."""
    t0 = time.perf_counter()
    sysm, x, box, v = load(system)
    t_build = time.perf_counter() - t0
    work = tempfile.mkdtemp()
    engine_run(sysm, x, box, work, {"run": steps, "thermostat": True, "trajectoryperiod": steps // INTERVALS,
                                    "timestep": dt}, precision=precision, velocities=v, skin=skin)
    speeds = [r["Current speed (ns/day)"] for r in read_csv(work)[1:]]
    print("SPEED", len(speeds) / sum(1 / v for v in speeds), flush=True)  # equal intervals: the harmonic mean
    print("PARTS", t_build, SECONDS["engine set-up"], SECONDS["engine run"], flush=True)


def timed(system, steps, precision, dt, skin, library):
    env = dict(os.environ)
    if library:
        env["ACEMD_LIBRARY"] = library
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--speed-worker", system, str(steps), precision,
                        str(dt), str(skin)], env=env, capture_output=True, text=True, cwd=ROOT)
    SECONDS["speed: subprocesses"] = SECONDS.get("speed: subprocesses", 0.0) + time.perf_counter() - t0
    for line in p.stdout.splitlines():
        if line.startswith("PARTS "):
            for k, v in zip(("speed: System build", "speed: engine set-up", "speed: engine run"), line.split()[1:]):
                SECONDS[k] = SECONDS.get(k, 0.0) + float(v)
    for line in p.stdout.splitlines():
        if line.startswith("SPEED "):
            return float(line.split()[1])
    raise RuntimeError(f"the speed run failed ({library or 'this build'}):\n{(p.stdout + p.stderr)[-1500:]}")


def engine_speed(system, libraries, precision, dt, skin, seconds, repeats):
    """ns/day of each library, timed alternately: {library: [repeats]}. The first run sets the length of the others
    to about `seconds` of simulation."""
    out = {lib: [] for lib in libraries}
    steps = 20_000 * INTERVALS
    for rep in range(repeats):
        for lib in libraries:
            out[lib].append(timed(system, steps, precision, dt, skin, lib))
            if rep == 0 and lib == libraries[0]:
                steps = max(INTERVALS, round(seconds * out[lib][0] / 86400 / (dt * 1e-6) / INTERVALS)) * INTERVALS
    return out


def openmm_speed(system, x_A):
    best = 0.0
    for rep in range(2):
        integ = mm.LangevinMiddleIntegrator(T * u.kelvin, 1 / u.picosecond, 4 * u.femtosecond)
        _, ctx = openmm_context(system, "single", integrator=integ)
        ctx.setPositions(x_A * 0.1)
        ctx.setVelocitiesToTemperature(T * u.kelvin, 1 + rep)
        integ.step(1000)
        ctx.getState(getEnergy=True)
        t0 = time.perf_counter()
        integ.step(2000)
        ctx.getState(getEnergy=True)
        steps = max(10_000, int(2000 / (time.perf_counter() - t0) * 15) // 1000 * 1000)
        t0 = time.perf_counter()
        integ.step(steps)
        ctx.getState(getEnergy=True)
        best = max(best, steps * 4e-6 / (time.perf_counter() - t0) * 86400)
        del ctx
    return best


# -- one system -------------------------------------------------------------------------------------------------------
def check(name, quick, baseline, speed, other, checks_on=True, openmm=False):
    SECONDS.clear()
    mark()
    system, positions, box, velocities = load(name)
    mark("System build")
    res = {"system": name, "atoms": system.getNumParticles()}
    print(f"{name} ({res['atoms']:,} atoms)", flush=True)
    if checks_on:
        res["checks"] = physics(system, positions, velocities, box, quick, other)
    if speed:
        res["speed"] = [measure_speed(name, system, positions, quick, baseline, openmm and dt == 4.0, dt, skin)
                        for dt, skin in ((4.0, 1.5), other)]
    total = sum(v for k, v in SECONDS.items() if not k.startswith(("engine ", "speed: ")) or k in
                ("speed: subprocesses", "speed: OpenMM"))
    res["seconds"] = dict(SECONDS, total=total)
    print("  time: " + ", ".join(f"{k} {v:.0f} s" for k, v in SECONDS.items()) + f"; total {total:.0f} s", flush=True)
    return res


def physics(system, positions, velocities, box, quick, other):
    n = system.getNumParticles()
    L = np.array([float(box[i][i].value_in_unit(u.angstrom)) for i in range(3)])
    mass = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)])
    group = constraint_groups(system)
    tmp = tempfile.mkdtemp()
    checks = []

    def say(what, value, limit, ok, unit=""):
        checks.append({"check": what, "value": value, "limit": limit, "ok": bool(ok)})
        print(f"  {'PASS' if ok else 'FAIL'}  {what:34s} {value:11.4g}   limit {limit:.4g} {unit}", flush=True)

    # step 0
    s_ref, c_ref = openmm_context(system, "double", tol=1e-6)
    c_ref.setPositions(positions * 0.1)
    c_ref.applyConstraints(1e-10)
    x0q = c_ref.getState(getPositions=True).getPositions(asNumpy=True)
    x0 = x0q.value_in_unit(u.angstrom)
    ref = energy_terms(s_ref, c_ref)
    F_ref = forces_at(c_ref, [x0])[0]
    _, c_def = openmm_context(system, "single")
    F_def = forces_at(c_def, [x0])[0]
    mark("step 0: OpenMM")
    engine_run(system, x0, box, os.path.join(tmp, "e0"), {"run": 0, "stepzero": True, "thermostat": False, "trajectoryperiod": 1})
    row = read_csv(os.path.join(tmp, "e0"))[0]
    say("energy, relative", abs(row["Potential"] - ref["Potential"]) / abs(ref["Potential"]), LIMITS["energy"],
        abs(row["Potential"] - ref["Potential"]) <= LIMITS["energy"] * abs(ref["Potential"]))
    bonded = max(abs(row[k] - ref[k]) for k in ("Bond", "Angle", "Dihedral") if k in row and k in ref)
    say("bonded terms, largest difference", bonded, LIMITS["bonded"], bonded <= LIMITS["bonded"], "kcal/mol")
    with tempfile.TemporaryDirectory() as w:
        F = tfa.engine_forces(system, x0q, box, w)
    mark("step 0: engine")
    eF, eF_omm = tfa.relative_error(system, x0q, F, F_ref), tfa.relative_error(system, x0q, F_def, F_ref)
    say("force error, step 0", eF, eF_omm, eF <= eF_omm, "(OpenMM's default PME)")

    # NVT, then from its last state: the applied force and NVE
    nvt = 25_000 if quick else 100_000
    st, _ = engine_run(system, x0, box, os.path.join(tmp, "nvt"), {"run": nvt, "thermostat": True, "trajectoryperiod": 500,
                                                                  "timestep": 4.0}, velocities=velocities)
    temps = np.array([r["Temperature (K)"] for r in read_csv(os.path.join(tmp, "nvt"))])
    t_mean = float(temps[len(temps) // 5:].mean())
    say("NVT temperature, K", t_mean, T, abs(t_mean - T) <= LIMITS["temperature"], f"+- {LIMITS['temperature']}")
    mark("NVT")
    pos, vel = st[0], st[1]

    def frames_engine():
        w = os.path.join(tmp, "applied")
        engine_run(system, pos, box, w, {"run": 16, "thermostat": False, "trajectoryperiod": 1, "stepzero": True,
                                         "trajectoryfile": "applied.dcd", "timestep": 4.0}, velocities=vel)
        f = read_dcd(os.path.join(w, "applied.dcd"))[-(WINDOW + 1):]
        return pos + (f - pos) - L * np.round((f - pos) / L)

    def frames_openmm():
        integ = mm.VerletIntegrator(0.004)
        integ.setConstraintTolerance(1e-6)
        _, ctx = openmm_context(system, "mixed", integrator=integ)
        ctx.setPositions(pos * 0.1)
        ctx.setVelocities(vel / AKMA)
        out = [pos]
        for _ in range(16):
            integ.step(1)
            out.append(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom))
        return np.array(out)[-(WINDOW + 1):]

    fr = [frames_engine(), frames_openmm()]
    mark("applied: trajectories")
    eA = [applied_error(f, forces_at(c_ref, f[1:-1]), mass, group, L, 4.0) for f in fr]
    mark("applied: OpenMM reference forces")
    say("force error, applied over 12 steps", eA[0], eA[1], eA[0] <= eA[1], "(OpenMM's default PME)")

    for dt, ns in ((4.0, 0.5 if quick else 2.0), (2.0, 0.25 if quick else 1.0)):
        steps = int(round(ns * 1e6 / dt))
        w = os.path.join(tmp, f"nve{dt:g}")
        engine_run(system, pos, box, w, {"run": steps, "thermostat": False, "trajectoryperiod": max(1, steps // 250),
                                         "timestep": dt}, velocities=vel)
        d, fl = drift(read_csv(w), n, dt)
        say(f"NVE drift, {dt:g} fs, {ns:g} ns", d, LIMITS["drift"], abs(d) <= LIMITS["drift"], "kcal/mol/atom/ns")
        say(f"NVE fluctuation, {dt:g} fs", fl, LIMITS["fluctuation"], fl <= LIMITS["fluctuation"], "kcal/mol/atom")
        mark(f"NVE {dt:g} fs")

    # Other run settings, same limits: a System must get the same physics whatever the run's settings
    st, _ = engine_run(system, x0, box, os.path.join(tmp, "min"), {"minimize": 200, "run": 0, "thermostat": False})
    c_ref.setPositions(np.asarray(st[0]) * 0.1)
    c_ref.applyConstraints(1e-10)
    xmq = c_ref.getState(getPositions=True).getPositions(asNumpy=True)
    xm = xmq.value_in_unit(u.angstrom)
    ref_m = energy_terms(s_ref, c_ref)["Potential"]
    engine_run(system, xm, box, os.path.join(tmp, "e0m"), {"run": 0, "stepzero": True, "thermostat": False,
                                                           "trajectoryperiod": 1})
    e_m = read_csv(os.path.join(tmp, "e0m"))[0]["Potential"]
    say("minimized: energy lowered, kcal/mol", e_m - row["Potential"], 0.0, e_m < row["Potential"])
    say("minimized: energy, relative", abs(e_m - ref_m) / abs(ref_m), LIMITS["energy"],
        abs(e_m - ref_m) <= LIMITS["energy"] * abs(ref_m))
    with tempfile.TemporaryDirectory() as w:
        F = tfa.engine_forces(system, xmq, box, w)
    eF = tfa.relative_error(system, xmq, F, forces_at(c_ref, [xm])[0])
    eF_omm = tfa.relative_error(system, xmq, forces_at(c_def, [xm])[0], forces_at(c_ref, [xm])[0])
    say("minimized: force error", eF, eF_omm, eF <= eF_omm, "(OpenMM's default PME)")
    mark("minimization")
    f = 0.5 if quick else 1.0
    for dt, skin, ns in ((1.0, None, 0.1 * f), (4.0, 1.0, 0.4 * f), (4.0, 2.0, 0.4 * f), (*other, 0.4 * f)):
        label = f"{dt:g} fs, skin {1.5 if skin is None else skin:g} A"
        steps = int(round(ns * 1e6 / dt))
        w = os.path.join(tmp, f"nve{dt:g}_{skin}")
        engine_run(system, pos, box, w, {"run": steps, "thermostat": False, "trajectoryperiod": max(1, steps // 250),
                                         "timestep": dt}, velocities=vel, skin=skin)
        d, fl = drift(read_csv(w), n, dt)
        say(f"NVE drift, {label}, {ns:g} ns", d, LIMITS["drift"], abs(d) <= LIMITS["drift"], "kcal/mol/atom/ns")
        say(f"NVE fluctuation, {label}", fl, LIMITS["fluctuation"], fl <= LIMITS["fluctuation"], "kcal/mol/atom")
        mark(f"NVE {label}")
    return checks


def measure_speed(name, system, positions, quick, baseline, openmm, dt, skin):
    mark()
    libs = [None] + ([baseline] if baseline else [])
    runs = engine_speed(name, libs, "single", dt, skin, 8 if quick else 10, 2 if quick else 3)
    res = {"timestep": dt, "skin": skin, "ns_day": runs[None]}
    print(f"  speed, {dt:g} fs, skin {skin:g} A: {np.mean(runs[None]):,.0f} ns/day "
          f"(runs {', '.join(f'{x:,.0f}' for x in runs[None])})", flush=True)
    if baseline:
        res["baseline_ns_day"] = runs[baseline]
        res["gain"] = float(np.mean(runs[None]) / np.mean(runs[baseline]) - 1)
        print(f"  baseline: {np.mean(runs[baseline]):,.0f} ns/day (runs {', '.join(f'{x:,.0f}' for x in runs[baseline])}): "
              f"this build is {res['gain']:+.1%}", flush=True)
    if openmm:
        mark()
        res["openmm_ns_day"] = openmm_speed(system, positions)
        res["ratio"] = float(np.mean(runs[None])) / res["openmm_ns_day"]
        mark("speed: OpenMM")
        print(f"  OpenMM: {res['openmm_ns_day']:,.0f} ns/day, ratio {res['ratio']:.2f}", flush=True)
    return res


def main():
    os.chdir(ROOT)  # the inputs' paths are relative to the repository
    if args.speed_worker:
        s, steps, precision, dt, skin = args.speed_worker
        return speed_worker(s, int(steps), precision, float(dt), float(skin))
    names = args.systems.split(",") if args.systems else (["tyk2"] if args.quick else ["tyk2", "dhfr", "bace"])
    unknown = [s for s in names if s not in tfa.SYSTEMS]
    if unknown:
        sys.exit(f"unknown system(s) {unknown}; choose from {list(tfa.SYSTEMS)}")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()
    out = {"gpu": gpu, "openmm": mm.__version__, "quick": args.quick, "baseline": args.baseline,
           "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
           "systems": []}
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    other = off_grid(seed)
    out["off_grid"] = {"seed": seed, "timestep": other[0], "skin": other[1]}
    print(f"GPU: {'; '.join(gpu)}   OpenMM {mm.__version__}   commit {out['commit']}", flush=True)
    print(f"Off-grid settings: {other[0]:g} fs, skin {other[1]:g} A (--seed {seed})", flush=True)
    for name in names:
        out["systems"].append(check(name, args.quick, args.baseline, not args.no_speed, other, not args.speed_only,
                                    args.openmm_speed))
        json.dump(out, open(args.out, "w"), indent=1)
    rows = [(s["system"], r) for s in out["systems"] for r in s.get("speed", []) if "gain" in r]
    if rows:  # the numbers to report: this build against the baseline, on this GPU, per system and run setting
        mean = float(np.exp(np.mean(np.log([1 + r["gain"] for _, r in rows]))) - 1)
        out["gain_over_baseline"] = {f"{s} {r['timestep']:g} fs skin {r['skin']:g}": r["gain"] for s, r in rows}
        out["gain_over_baseline"]["geometric_mean"] = mean
        json.dump(out, open(args.out, "w"), indent=1)
        print(f"\nSpeed on {gpu[0] if gpu else 'this GPU'} (ns/day, mean of the runs; the off-grid row is drawn "
              f"with --seed {seed}):\n")
        print("| System | Time step, skin | Baseline | This build | Gain |\n|---|---|---|---|---|")
        for s, r in rows:
            print(f"| {s} | {r['timestep']:g} fs, {r['skin']:g} A | {np.mean(r['baseline_ns_day']):,.0f} | "
                  f"{np.mean(r['ns_day']):,.0f} | {r['gain']:+.1%} |")
        print(f"| geometric mean | | | | {mean:+.1%} |")
    failed = [(s["system"], c["check"]) for s in out["systems"] for c in s.get("checks", []) if not c["ok"]]
    print(f"\n{len(failed)} check(s) failed" + (": " + "; ".join(f"{s} {c}" for s, c in failed) if failed else "") +
          f". Numbers in {args.out}.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
