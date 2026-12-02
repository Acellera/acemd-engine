"""LJ-PME checks against converged OpenMM LJPME on a CUDA GPU.

Run python tests/test_ljpme.py for the full check of combined and separate
dispersion. Use --quick for shorter NVE runs. --fixtures shares prepared
inputs between libraries and between timing and physics runs.
"""
import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import openmm as mm
from openmm import app, unit as u

from test_force_accuracy import relative_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# The repository's verification helpers parse their own command line on import.
argv = sys.argv
try:
    sys.argv = argv[:1]
    import check
finally:
    sys.argv = argv

PUBLIC = ("dhfr", "dhfr_ortho", "tyk2", "bace", "apoa1")
SYSTEMS = (*PUBLIC, "water50")
MODES = ("combined", "separate")
SEED = 20261202
# For neutral tile probes, a 9 A cutoff and a 1.5 A skin give 16, 13,
# 11, and 10 cells per axis at these edge lengths in angstroms.
TILE_BOXES = {9: 86., 10: 72., 11: 62., 12: 55.}
TILE_SYSTEMS = {8: "apoa1", 13: "water50"}


@contextmanager
def mode_env(mode):
    settings = {"ACEMD_LJPME": "1", "ACEMD_LJPME_SEPARATE": "1" if mode == "separate" else None}
    previous = {key: os.environ.get(key) for key in settings}
    try:
        for key, value in settings.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def reference_context(system, precision, tolerance=None, integrator=None):
    ref = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = next(f for f in ref.getForces() if isinstance(f, mm.NonbondedForce))
    nb.setNonbondedMethod(mm.NonbondedForce.LJPME)
    nb.setUseSwitchingFunction(False)
    return check.openmm_context(ref, precision, tol=tolerance, integrator=integrator)


def build(name):
    if name in PUBLIC:
        return check.build(name)
    ff = app.ForceField("amber14/tip3p.xml")
    model = app.Modeller(app.Topology(), [])
    model.addSolvent(ff, boxSize=mm.Vec3(5, 5, 5)*u.nanometer)
    system = ff.createSystem(model.topology, nonbondedMethod=app.PME, nonbondedCutoff=.9*u.nanometer,
                             constraints=app.HBonds, rigidWater=True, flexibleConstraints=True)
    integrator = mm.LangevinMiddleIntegrator(300., 1., .004)
    integrator.setRandomNumberSeed(SEED)
    integrator.setConstraintTolerance(1e-6)
    _, context = reference_context(system, "mixed", integrator=integrator)
    context.setPositions(model.positions)
    context.applyConstraints(1e-6)
    mm.LocalEnergyMinimizer.minimize(context, 10., 500)
    context.setVelocitiesToTemperature(300., SEED)
    integrator.step(4000)
    x = context.getState(getPositions=True).getPositions(asNumpy=True)
    return system, x, model.topology.getPeriodicBoxVectors()


def fixture(directory, name):
    xml, archive = directory / f"{name}.xml", directory / f"{name}.npz"
    if not (xml.exists() and archive.exists()):
        system, pos, box = build(name)
        xml.write_text(mm.XmlSerializer.serialize(system))
        np.savez(archive, positions=pos.value_in_unit(u.angstrom), box=[v.value_in_unit(u.angstrom) for v in box])
        print(f"Prepared {name}, {system.getNumParticles()} atoms.", flush=True)
    system = mm.XmlSerializer.deserialize(xml.read_text())
    with np.load(archive) as arrays:
        return system, arrays["positions"]*u.angstrom, arrays["box"]*u.angstrom


def engine_run(system, x, box, work, settings, velocities=None, precision="mixed", dump=False):
    from acemd_engine import Engine, run_settings, system_arrays

    work.mkdir(parents=True, exist_ok=True)
    records = system_arrays(system)
    b = box.value_in_unit(u.angstrom)
    records.update(positions=np.asarray(x), box=np.diag(b), box_tilt=b[(1, 2, 2), (0, 0, 1)],
                   temperature=300., output_dir=str(work))
    if velocities is not None:
        records["velocities"] = velocities
    records.update(run_settings(dict(thermostattemperature=300., thermostatdamping=1., **settings),
                                {"precision": precision}))
    records["seed"] = SEED
    records["ljpme"] = 1

    parent = logging.getLogger("acemd")
    level = parent.level
    parent.setLevel(logging.INFO)
    lines = []

    class Capture(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler = Capture()
    parent.addHandler(handler)
    previous = os.environ.get("ACEMD_DUMP_FORCES")
    if dump:
        os.environ["ACEMD_DUMP_FORCES"] = str(work / "force.bin")
    try:
        engine = Engine()
        try:
            engine.set(records)
            engine.initialize()
            engine.run()
            state = engine.state()
        finally:
            engine.close()
    finally:
        (work / "engine.log").write_text("\n".join(lines)+"\n")
        parent.removeHandler(handler)
        parent.setLevel(level)
        if dump:
            if previous is None:
                os.environ.pop("ACEMD_DUMP_FORCES", None)
            else:
                os.environ["ACEMD_DUMP_FORCES"] = previous
    assert all(np.isfinite(v).all() for v in state[:-1])
    assert not any("constraints" in line and "failed for" in line for line in lines), lines
    return state, lines


def mesh_info(work, box):
    path = work / "engine.log"
    log = path.read_text() if path.exists() else ""
    measured = re.search(r"LJ-PME BCC tile (\d+)", log)
    cell = re.search(r"Nonbonded \(NT cells\): (\d+) x (\d+) x (\d+) cells", log)
    grid = re.search(r"coherent BCC (\d+)\^3 x 2, cutoff .* P(\d+) ", log)
    tile = None
    if measured:
        tile = int(measured[1])
    elif cell and grid:
        n, p = map(int, grid.groups())
        length = np.asarray(np.diag(box.value_in_unit(u.angstrom)), dtype=np.float32)
        gs = np.float32(n) * (np.float32(1.)/length)
        margin = .75*gs + np.float32(8*np.finfo(np.float32).eps*n)
        tile = p+max(int(np.ceil(2*n/int(c)+2*float(m))) for c,m in zip(cell.groups(),margin))
    route = "combined" if "BCC mesh (combined pass)" in log else "separate"
    return dict(tile=tile, route=route)


def tile_fixture(edge):
    """Neutral LJ groups across the periodic faces, with no Coulomb contribution."""
    system = mm.System()
    box = np.diag([edge]*3)*u.angstrom
    system.setDefaultPeriodicBoxVectors(*box)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(.9*u.nanometer)
    system.addForce(nb)
    positions = []
    rng = np.random.default_rng(SEED)
    for corner in np.ndindex(3, 3, 3):
        for offset in np.ndindex(2, 2, 2):
            x = edge*np.array(corner)/3+4.*(np.array(offset)-.5)
            positions.append((x+rng.uniform(-.25,.25,3)) % edge)
            system.addParticle(39.948*u.dalton)
            nb.addParticle(0., .33+.01*offset[0], .7+.2*offset[1])
    return system, np.array(positions)*u.angstrom, box


def check_neutral_tile(edge, work):
    system, pos, box = tile_fixture(edge)
    _, ref = reference_context(system, "double", 1e-6)
    ref.setPositions(pos)
    e_ref = ref.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
    x = pos.value_in_unit(u.angstrom)
    f_ref = check.forces_at(ref, [x])[0]
    engine_run(system, x, box, work, {"run": 0, "stepzero": True, "trajectoryperiod": 1}, dump=True)
    force = np.fromfile(work/"force.bin", np.float32).reshape(-1,4)[:, :3]
    f_error = float(np.linalg.norm(force-f_ref)/np.linalg.norm(f_ref))
    e_error = abs(check.read_csv(work)[0]["Potential"]/e_ref-1)
    checks = [
        dict(check="relative energy", value=e_error, limit=1e-3, ok=e_error<=1e-3),
        dict(check="relative force", value=f_error, limit=5e-4, ok=f_error<=5e-4),
    ]
    return dict(mesh_info(work, box), checks=checks)


def run_tiles(work, directory, out=None):
    results = {}
    with mode_env("combined"):
        for tile in range(8, 14):
            location = work / f"tile{tile}"
            expected_route = "combined" if tile <= 12 else "separate"
            try:
                if tile in TILE_SYSTEMS:
                    result = check_fixture(TILE_SYSTEMS[tile], "combined", directory, location, force_only=True)
                else:
                    result = check_neutral_tile(TILE_BOXES[tile], location)
                result["ok"] = (result["tile"] == tile and result["route"] == expected_route
                                and all(check["ok"] for check in result["checks"]))
            except RuntimeError as err:
                result = dict(error=str(err), ok=False)
            result.update(expected_tile=tile, expected_route=expected_route)
            results[tile] = result
            print(f"{'PASS' if result['ok'] else 'FAIL'} tile {tile}. {result}", flush=True)
            if out:
                out.write_text(json.dumps(results,indent=2)+"\n")
    return all(r["ok"] for r in results.values())


def check_fixture(system, mode, directory, work, quick=False, force_only=False):
    sys, positions, box = fixture(directory, system)
    n = sys.getNumParticles()
    L = np.diag(box.value_in_unit(u.angstrom))
    mass = np.array([sys.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)])
    data = {"checks": []}

    def say(label, value, limit):
        row = dict(check=label, value=float(value), limit=float(limit), ok=bool(np.isfinite(value) and abs(value)<=limit))
        data["checks"].append(row)
        print(f"{'PASS' if row['ok'] else 'FAIL'} {system} {mode} {label}. {value:.9g}, limit {limit:.9g}.", flush=True)

    s_ref, ref = reference_context(sys, "double", 1e-6)
    ref.setPositions(positions)
    ref.applyConstraints(1e-10)
    x = ref.getState(getPositions=True).getPositions(asNumpy=True)
    e_ref = check.energy_terms(s_ref, ref)
    pos = x.value_in_unit(u.angstrom)
    f_ref = check.forces_at(ref, [pos])[0]
    _, default = reference_context(sys, "single")
    f_default = check.forces_at(default, [pos])[0]
    del default
    zero = work / "step0"
    try:
        engine_run(sys, pos, box, zero, {"run": 0, "stepzero": True, "trajectoryperiod": 1}, dump=True)
    finally:
        data.update(mesh_info(zero, box))
        print(f"{system} {mode}. BCC tile {data['tile']}. Dispersion route {data['route']}.", flush=True)
    f = np.fromfile(zero / "force.bin", np.float32).reshape(-1,4)[:, :3]
    row = check.read_csv(zero)[0]
    say("relative energy", abs(row["Potential"]/e_ref["Potential"]-1), 1e-3)
    say("bonded terms", max((abs(row[k]-e_ref[k]) for k in ("Bond","Angle","Dihedral") if k in e_ref), default=0.), .05)
    say("projected step 0 force", relative_error(sys,x,f,f_ref), relative_error(sys,x,f_default,f_ref))
    if force_only:
        return data

    steps = 25000 if quick else 100000
    nvt = work / "nvt"
    st, _ = engine_run(sys, pos, box, nvt, {"run": steps, "thermostat": True, "trajectoryperiod": 500})
    temps = np.array([r["Temperature (K)"] for r in check.read_csv(nvt)])
    say("NVT temperature error", temps[len(temps)//5:].mean()-300., 1.)
    pos, vel = st[:2]

    applied = work / "applied"
    engine_run(sys, pos, box, applied, {"run":16, "thermostat":False, "trajectoryperiod":1,
                                       "trajectoryfile":"applied.dcd", "stepzero":True}, vel)
    acemd = check.read_dcd(applied / "applied.dcd")[-(check.WINDOW+1):]
    integ = mm.VerletIntegrator(.004)
    integ.setConstraintTolerance(1e-6)
    _, ctx = reference_context(sys, "mixed", integrator=integ)
    ctx.setPositions(pos*u.angstrom)
    ctx.setVelocities(vel/check.AKMA)
    omm = [pos]
    for _ in range(16):
        integ.step(1)
        omm.append(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom))
    del ctx
    groups = check.constraint_groups(sys)

    def compare(frames):
        return check.applied_error(frames, check.forces_at(ref, frames[1:-1]), mass, groups, L, 4.)

    say("applied force over 12 steps", compare(acemd), compare(np.array(omm[-(check.WINDOW+1):])))
    del ref
    for dt, ns in ((4., .5 if quick else 2.), (2., .25 if quick else 1.)):
        steps = round(ns*1e6/dt)
        out = work / f"nve{dt:g}"
        engine_run(sys, pos, box, out, {"run":steps, "thermostat":False, "timestep":dt,
                                       "trajectoryperiod":steps//250}, vel)
        drift, fluctuation = check.drift(check.read_csv(out), n, dt)
        say(f"NVE drift at {dt:g} fs", drift, .02)
        say(f"NVE fluctuation at {dt:g} fs", fluctuation, .002)
    return data


def run_cases(systems, modes, directory, work, quick=False, force_only=False, out=None):
    results = {}
    for mode in modes:
        with mode_env(mode):
            for name in systems:
                print(f"{name} {mode}", flush=True)
                location = work / f"{name}-{mode}"
                try:
                    row = check_fixture(name, mode, directory, location, quick, force_only)
                except RuntimeError as err:
                    _, _, box = fixture(directory, name)
                    row = dict(mesh_info(location/"step0", box), error=str(err), checks=[])
                    print(f"ERROR {name} {mode}. {err}", flush=True)
                results[f"{name}/{mode}"] = row
                if out:
                    out.write_text(json.dumps(results,indent=2)+"\n")
    return all(r["checks"] and all(c["ok"] for c in r["checks"]) for r in results.values())


def test_ljpme_tiles():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        directory = work/"fixtures"
        directory.mkdir()
        assert run_tiles(work, directory)


def test_ljpme():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/"fixtures").mkdir()
        assert run_cases(SYSTEMS, MODES, work/"fixtures", work)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--out", type=Path)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--force-only", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--tiles-only", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = args.work or Path(tmp)
        cache = args.fixtures or work/"fixtures"
        cache.mkdir(parents=True, exist_ok=True)
        if args.prepare_only:
            for name in args.systems:
                fixture(cache, name)
        elif args.tiles_only:
            sys.exit(0 if run_tiles(work, cache, args.out) else 1)
        else:
            cases = run_cases(args.systems, args.modes, cache, work,
                              args.quick, args.force_only, args.out)
            tiles = True if args.force_only else run_tiles(work, cache)
            sys.exit(0 if cases and tiles else 1)
