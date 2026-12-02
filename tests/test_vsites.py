"""Virtual site force transfer and four site water validation on one CUDA GPU.

Run python tests/test_vsites.py for the full check. Use --fixtures to share
equilibrated inputs between builds and --quick for a short validation run.
"""
import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import openmm as mm
from openmm import app, unit as u

from test_force_accuracy import relative_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# The existing verification helpers parse their own command line on import.
argv = sys.argv
try:
    sys.argv = argv[:1]
    import check
finally:
    sys.argv = argv

SYSTEMS = {
    "dhfr_tip4pew": ("tip4pew", True, 6.223),
    "dhfr_opc": ("opc", True, 6.223),
    "water_tip4pew": ("tip4pew", False, 7.8),
    "water_opc": ("opc", False, 6.223),
}
SEED = 20261202


def build(name):
    """Build the same periodic system for the engine and OpenMM."""
    model, protein, length = SYSTEMS[name]
    ff = app.ForceField("amber14-all.xml", f"amber14/{model}.xml")
    if protein:
        pdb = app.PDBFile(str(ROOT / "inputs/dhfr.pdb"))
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.delete([r for r in modeller.topology.residues() if r.name == "HOH"])
    else:
        modeller = app.Modeller(app.Topology(), [])
    # TIP4P-Ew provides the packing template. The selected force field supplies
    # the constraints, virtual site geometry, charges, and ion parameters.
    state = random.getstate()
    try:
        random.seed(SEED)
        modeller.addSolvent(ff, model="tip4pew", boxSize=mm.Vec3(length, length, length) * u.nanometer,
                            ionicStrength=(.15 if protein else 0.) * u.molar)
    finally:
        random.setstate(state)
    box = modeller.topology.getPeriodicBoxVectors()
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=.9 * u.nanometer,
                             switchDistance=.75 * u.nanometer, constraints=app.HBonds, rigidWater=True,
                             flexibleConstraints=True, hydrogenMass=4.032 * u.dalton)
    return system, modeller.positions, box


def fixture(directory, name):
    """Cache a minimized and equilibrated input for comparisons across libraries."""
    path = directory / f"{name}.npz"
    xml = directory / f"{name}.xml"
    if not (path.exists() and xml.exists()):
        system, positions, box = build(name)
        integrator = mm.LangevinMiddleIntegrator(300., 1., .004)
        integrator.setRandomNumberSeed(SEED)
        integrator.setConstraintTolerance(1e-6)
        _, ctx = check.openmm_context(system, "mixed", integrator=integrator)
        ctx.setPositions(positions)
        ctx.applyConstraints(1e-6)
        ctx.computeVirtualSites()
        mm.LocalEnergyMinimizer.minimize(ctx, 10., 500)
        ctx.setVelocitiesToTemperature(300., SEED)
        integrator.step(4000)
        x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
        xml.write_text(mm.XmlSerializer.serialize(system))
        np.savez(path, positions=x, box=[v.value_in_unit(u.angstrom) for v in box])
        print(f"Prepared {name}. {len(x)} sites. OpenMM minimization and 16 ps equilibration.", flush=True)
    system = mm.XmlSerializer.deserialize(xml.read_text())
    with np.load(path) as arrays:
        return system, arrays["positions"] * u.angstrom, arrays["box"] * u.angstrom


@contextmanager
def dump_forces(path):
    key = "ACEMD_DUMP_FORCES"
    previous = os.environ.get(key)
    os.environ[key] = str(path)
    try:
        yield
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


def engine_run(system, x, box, work, settings, velocities=None, precision="mixed"):
    logger = logging.getLogger("acemd")
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        state, lines = check.engine_run(system, x, box, str(work), settings, precision=precision,
                                        velocities=velocities)
    finally:
        logger.setLevel(level)
    assert all(np.isfinite(a).all() for a in state[:-1])
    assert not any("constraints" in line and "failed for" in line for line in lines), lines
    return state, lines


def force_reference(context, x):
    context.setPositions(x * u.angstrom)
    context.computeVirtualSites()
    force = context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(check.KC)
    return np.array(force)


def engine_initial(system, x, box, work, precision="mixed"):
    path = work / "force.bin"
    with dump_forces(path):
        state, _ = engine_run(system, x, box, work, {"run": 0, "stepzero": True, "trajectoryperiod": 1},
                              precision=precision)
    f = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(float)
    return state, f, check.read_csv(work)[0]


def check_water(name, directory, work, quick=False, force_only=False):
    system, positions, box = fixture(directory, name)
    mass = np.array([system.getParticleMass(i).value_in_unit(u.dalton)
                     for i in range(system.getNumParticles())])
    physical = mass > 0
    assert np.count_nonzero(~physical) > 0
    L = np.diag(box.value_in_unit(u.angstrom))
    results = []

    def result(label, value, limit):
        ok = bool(np.isfinite(value) and abs(value) <= limit)
        results.append(dict(check=label, value=float(value), limit=float(limit), ok=ok))
        print(f"{'PASS' if ok else 'FAIL'} {name} {label}. {value:.8g}, limit {limit:.8g}.", flush=True)

    s_ref, ref = check.openmm_context(system, "double", tol=1e-6)
    ref.setPositions(positions)
    ref.applyConstraints(1e-10)
    ref.computeVirtualSites()
    x = ref.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
    e_ref = check.energy_terms(s_ref, ref)
    f_ref = force_reference(ref, x)
    _, default = check.openmm_context(system, "single")
    f_default = force_reference(default, x)
    del default
    _, f, energy = engine_initial(system, x, box, work / "step0")
    result("relative energy", abs(energy["Potential"] / e_ref["Potential"] - 1), 1e-3)
    bonded = max((abs(energy[k]-e_ref[k]) for k in ("Bond", "Angle", "Dihedral") if k in e_ref), default=0.)
    result("bonded terms", bonded, .05)
    # OpenMM can retain a site's raw force after distributing it. Only forces
    # on the integrated particles enter the constrained equations of motion.
    f[~physical] = f_ref[~physical] = f_default[~physical] = 0.
    x_quantity = x * u.angstrom
    result("projected step 0 force", relative_error(system, x_quantity, f, f_ref),
           relative_error(system, x_quantity, f_default, f_ref))
    if force_only:
        return results

    nvt = 25000 if quick else 100000
    nvt_dir = work / "nvt"
    st, _ = engine_run(system, x, box, nvt_dir, {"run": nvt, "thermostat": True, "trajectoryperiod": 500})
    rows = check.read_csv(nvt_dir)
    temps = np.array([r["Temperature (K)"] for r in rows])
    result("NVT temperature error", temps[len(temps)//5:].mean() - 300., 1.)
    pos, vel = st[:2]

    trace_dir = work / "applied"
    engine_run(system, pos, box, trace_dir, {"run": 16, "thermostat": False, "stepzero": True,
                                            "trajectoryperiod": 1, "trajectoryfile": "applied.dcd"}, vel)
    acemd = check.read_dcd(trace_dir / "applied.dcd")[-(check.WINDOW+1):]
    omm_integ = mm.VerletIntegrator(.004)
    omm_integ.setConstraintTolerance(1e-6)
    _, ctx = check.openmm_context(system, "mixed", integrator=omm_integ)
    ctx.setPositions(pos * u.angstrom)
    ctx.computeVirtualSites()
    ctx.setVelocities(vel / check.AKMA)
    omm = [pos]
    for _ in range(16):
        omm_integ.step(1)
        omm.append(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom))
    del ctx

    groups = check.constraint_groups(system)

    def applied(frames):
        forces = np.array([force_reference(ref, frame) for frame in frames[1:-1]])
        forces[:, ~physical] = 0.
        return check.applied_error(frames, forces, mass, groups, L, 4.)

    result("applied force over 12 steps", applied(acemd), applied(np.array(omm[-(check.WINDOW+1):])))
    del ref
    for dt, ns in ((4., .5 if quick else 2.), (2., .25 if quick else 1.)):
        steps = round(ns * 1e6 / dt)
        directory = work / f"nve{dt:g}"
        engine_run(system, pos, box, directory, {"run": steps, "thermostat": False, "timestep": dt,
                                                "trajectoryperiod": steps//250}, vel)
        drift, fluctuation = check.drift(check.read_csv(directory), np.count_nonzero(physical), dt)
        result(f"NVE drift at {dt:g} fs", drift, .02)
        result(f"NVE fluctuation at {dt:g} fs", fluctuation, .002)
    return results


def general_sites(work, shared):
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(nb.NoCutoff)
    for charge in (0., 0., 0., 0., 0., -1., .6, .4):
        system.addParticle(12. if system.getNumParticles() < 6 else 0.)
        nb.addParticle(charge, .25, 0.)
    system.addForce(nb)
    system.setVirtualSite(6, mm.TwoParticleAverageSite(0, 1, .6, .4))
    p = 1 if shared else 2
    system.setVirtualSite(7, mm.ThreeParticleAverageSite(p, 3, 4, .4, .35, .25))
    x = np.array([[0, 0, 0], [1, 2, 0], [0, 4, 1], [1, 4, 0], [0, 5, 0],
                  [4, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=float)
    box = np.eye(3) * 40 * u.angstrom
    ctx = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    f = force_reference(ctx, x)
    expected = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
    state, engine, energy = engine_initial(system, x, box, work)
    np.testing.assert_allclose(state[0], expected, atol=1e-6, rtol=0.)
    np.testing.assert_allclose(engine[:6], f[:6], atol=2e-5, rtol=1e-6)
    np.testing.assert_array_equal(engine[6:], 0.)
    ref_energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
    assert abs(energy["Potential"] - ref_energy) <= .005001
    print(f"PASS general 2 and 3 parent sites. Shared parents {shared}.", flush=True)


def test_general_sites():
    with tempfile.TemporaryDirectory() as work:
        for shared in (False, True):
            general_sites(Path(work) / str(shared), shared)


def main(args, cache, work):
    cache.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        for name in args.systems:
            fixture(cache, name)
        return True
    if args.coverage:
        os.environ["ACEMD_NB_CHECK_COVER"] = "1"
        os.environ["ACEMD_AUDIT_REFILL"] = "1"
        for name in args.systems:
            system, x, box = fixture(cache, name)
            _, lines = engine_run(system, x.value_in_unit(u.angstrom), box, work / name,
                                  {"run": 1250, "trajectoryperiod": 1250, "thermostat": True}, precision="single")
            print(f"PASS {name} pair and refill audit over 1250 steps.", flush=True)
            print("\n".join(line for line in lines if any(v in line for v in
                  ("travel plan", "LJ-role", "BCC selection", "split", "nbpairs", "bpairs builds"))), flush=True)
        return True
    for shared in (False, True):
        general_sites(work / str(shared), shared)
    results = {}
    for name in args.systems:
        results[name] = check_water(name, cache, work / name, args.quick, args.force_only)
        if args.out:
            args.out.write_text(json.dumps(results, indent=2) + "\n")
    return all(r["ok"] for rows in results.values() for r in rows)


def test_four_site_water():
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for name in SYSTEMS:
            assert all(row["ok"] for row in check_water(name, root, root / name))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    p.add_argument("--out", type=Path)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--force-only", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--coverage", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        sys.exit(0 if main(args, args.fixtures or Path(work) / "fixtures", Path(work)) else 1)
