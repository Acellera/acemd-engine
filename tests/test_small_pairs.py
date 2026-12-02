"""Check the all-pairs nonbonded path against double precision OpenMM CUDA.

Run `python tests/test_small_pairs.py`. The fixtures cover vacuum, reaction
field, orthorhombic and triclinic PME, and all three LJ switch options.
"""

import csv
import logging
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

from test_force_accuracy import ROOT, relative_error
from acemd_engine import Engine, run_settings, system_arrays

SEED = 30173
FORCE_UNIT = u.kilocalorie_per_mole / u.angstrom
ENERGY_UNIT = u.kilocalorie_per_mole
CASES = ("peptide", "dhfr_vac", "dhfr_cut", "bace_vac", "bace_cut",
         "water_small_pme", "water_small_rf", "water_small_tri")


def solute(name):
    pdb = app.PDBFile(str(Path(ROOT) / "inputs" / ("bace.pdb" if name.startswith("bace") else "dhfr.pdb")))
    model = app.Modeller(pdb.topology, pdb.positions)
    residues = [r for r in model.topology.residues() if {"N", "CA", "C"} <= {a.name for a in r.atoms()}]
    if name == "peptide":
        residues = residues[:12]
    model.delete(set(model.topology.residues()) - set(residues))
    model.topology.setPeriodicBoxVectors(None)
    end = {a.name: a for a in list(model.topology.residues())[-1].atoms()}
    if "OXT" not in end:
        # Reflect O about the CA-C axis to put OXT in the CA-C-O plane.
        positions = model.positions.value_in_unit(u.nanometer)
        ca, c, o = (np.array(positions[end[a].index]) for a in ("CA", "C", "O"))
        axis = (ca - c) / np.linalg.norm(ca - c)
        bond = o - c
        oxygen = model.topology.addAtom("OXT", app.element.oxygen, end["C"].residue)
        model.topology.addBond(end["C"], oxygen)
        model.positions.append(mm.Vec3(*(c + 2 * np.dot(bond, axis) * axis - bond)) * u.nanometer)
    ff = app.ForceField("amber14-all.xml")
    previous = random.getstate()
    try:
        random.seed(SEED)
        model.addHydrogens(ff, platform=mm.Platform.getPlatformByName("Reference"))
    finally:
        random.setstate(previous)
    return model, ff


def water(triclinic):
    ff = app.ForceField("amber14/tip3p.xml")
    model = app.Modeller(app.Topology(), [])
    if triclinic:
        # Reduced BCC primitive cell. The nearest-image cell is a truncated octahedron.
        length = 3.8
        vectors = (mm.Vec3(length, 0, 0), mm.Vec3(length / 3, 2 * math.sqrt(2) * length / 3, 0),
                   mm.Vec3(-length / 3, math.sqrt(2) * length / 3, math.sqrt(2 / 3) * length))
        model.addSolvent(ff, boxVectors=tuple(v * u.nanometer for v in vectors), neutralize=False)
    else:
        model.addSolvent(ff, boxSize=mm.Vec3(3.5, 3.5, 3.5) * u.nanometer, neutralize=False)
    return model, ff


def small_tile_fixture(n):
    system = mm.System()
    nb = mm.NonbondedForce()
    positions = []
    for i in range(n):
        system.addParticle(35.)
        positions.append(mm.Vec3(.36 * (i % 4), .36 * ((i // 4) % 4), .36 * (i // 16)))
        # Distinct sigma values exercise global LJ loads when there are more than 32 types.
        nb.addParticle(.4 if i % 2 == 0 else -.4, .26 + .001 * i, .25)
    nb.addException(0, n - 1, 0., 1., 0.)
    nb.addException(1, n - 2, -.06, .27, .05)
    system.addForce(nb)
    return system, positions * u.nanometer


def nb_force(system):
    return next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))


def fixture(name, switch="openmm"):
    if name.startswith("water"):
        model, ff = water(name == "water_small_tri")
        method = app.CutoffPeriodic if name == "water_small_rf" else app.PME
        system = ff.createSystem(model.topology, nonbondedMethod=method, nonbondedCutoff=.9 * u.nanometer,
                                 rigidWater=True)
        start = .75
    else:
        model, ff = solute(name)
        method = app.CutoffNonPeriodic if name.endswith("_cut") else app.NoCutoff
        system = ff.createSystem(model.topology, nonbondedMethod=method, nonbondedCutoff=2. * u.nanometer,
                                 constraints=app.HBonds, hydrogenMass=3.024 * u.dalton)
        start = 1.6
    nb = nb_force(system)
    nb.setUseDispersionCorrection(False)
    nb.setUseSwitchingFunction(method != app.NoCutoff and switch != "none")
    if nb.getUseSwitchingFunction():
        nb.setSwitchingDistance(start * u.nanometer)
    return system, model.positions


def reference_system(system, switch):
    if switch != "charmm":
        return system
    # OpenMM's built-in switch uses r. The ACEMD switch is the cubic in r squared.
    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = nb_force(reference)
    rc = nb.getCutoffDistance().value_in_unit(u.nanometer)
    rs = nb.getSwitchingDistance().value_in_unit(u.nanometer)
    lj = mm.CustomNonbondedForce("4*eps*t*(t-1)*(1-x)^2*(1+2*x); t=(sig/r)^6;"
                                "sig=0.5*(s1+s2); eps=sqrt(e1*e2); x=max(0,(r^2-rs2)*invwidth)")
    lj.addGlobalParameter("rs2", rs * rs)
    lj.addGlobalParameter("invwidth", 1 / (rc * rc - rs * rs))
    lj.addPerParticleParameter("s")
    lj.addPerParticleParameter("e")
    lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    lj.setCutoffDistance(nb.getCutoffDistance())
    for i in range(nb.getNumParticles()):
        q, s, e = nb.getParticleParameters(i)
        lj.addParticle([s.value_in_unit(u.nanometer), e.value_in_unit(u.kilojoule_per_mole)])
        nb.setParticleParameters(i, q, s, 0.)
    for i in range(nb.getNumExceptions()):
        a, b, _, _, _ = nb.getExceptionParameters(i)
        lj.addExclusion(a, b)
    nb.setUseSwitchingFunction(False)
    reference.addForce(lj)
    return reference


def context(system, switch="openmm"):
    integrator = mm.VerletIntegrator(.002)
    integrator.setConstraintTolerance(1e-10)
    reference = reference_system(system, switch)
    result = mm.Context(reference, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    result.fixture_system = reference
    return result


def engine_run(system, positions, work, settings, switch="openmm", velocities=None, forces=False,
               deterministic=False, force_only=False):
    records = system_arrays(system)
    records.update(run_settings({"thermostattemperature": 300., "thermostatdamping": 5.,
                                 "timestep": 2., **settings},
                                {"precision": "mixed", "deterministic": deterministic}))
    records["positions"] = np.asarray(positions.value_in_unit(u.angstrom))
    box = np.array([v.value_in_unit(u.angstrom) for v in system.getDefaultPeriodicBoxVectors()])
    records["box"] = np.diag(box).copy()
    records["box_tilt"] = box[1, 0], box[2, 0], box[2, 1]
    records["output_dir"] = str(work)
    records["temperature"] = 300.
    records["seed"] = SEED
    records["openmm_switch"] = int(switch == "openmm")
    if system.usesPeriodicBoundaryConditions():
        # A 15 A list request gives four cells across the cubic water fixture.
        records["pairlist_distance"] = 15.
    dump = Path(work) / "forces.bin"
    previous = {k: os.environ.get(k) for k in ("ACEMD_DUMP_FORCES", "ACEMD_DUMP_FORCES_ONLY")}
    if forces:
        os.environ["ACEMD_DUMP_FORCES"] = str(dump)
        if force_only:
            os.environ["ACEMD_DUMP_FORCES_ONLY"] = "1"
    if velocities is not None:
        records["velocities"] = velocities
    engine = Engine()
    try:
        engine.set(records)
        engine.initialize()
        engine.run()
        return engine.state()[:2]
    finally:
        engine.close()
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def rows(work):
    with (Path(work) / "output.csv").open() as stream:
        return list(csv.DictReader(stream))


def snapshot(system, positions, work, switch, deterministic=False, force_only=False):
    engine_run(system, positions, work, {"run": 0, "stepzero": True, "thermostat": False, "trajectoryperiod": 1},
               switch, forces=True, deterministic=deterministic, force_only=force_only)
    force = np.fromfile(Path(work) / "forces.bin", np.float32).reshape(-1, 4)[:, :3]
    return force, float(rows(work)[0]["Potential"])


def stepzero(system, positions, work, switch):
    ref = context(system, switch)
    ref.setPositions(positions)
    ref.applyConstraints(1e-10)
    state = ref.getState(positions=True, forces=True, energy=True)
    x = state.getPositions(asNumpy=True)
    fref = state.getForces(asNumpy=True).value_in_unit(FORCE_UNIT)
    eref = state.getPotentialEnergy().value_in_unit(ENERGY_UNIT)
    f, e = snapshot(system, x, work, switch, force_only=True)
    return x, (relative_error(system, x, f, fref), abs(e - eref) / abs(eref))


def drift_fit(steps, energies, n):
    time = np.asarray(steps) * 2e-6
    energy = np.asarray(energies) / n
    slope, intercept = np.polyfit(time, energy, 1)
    return slope, np.std(energy - (slope * time + intercept))


def reference_nve(system, positions, velocities, switch, steps, period):
    ref = context(system, switch)
    ref.setPositions(positions)
    ref.setVelocities(velocities / 0.4888821)  # A/AKMA to nm/ps
    ref.applyConstraints(1e-10)
    ref.applyVelocityConstraints(1e-10)
    energies = []
    for _ in range(0, steps, period):
        ref.getIntegrator().step(period)
        state = ref.getState(energy=True)
        energies.append((state.getPotentialEnergy()+state.getKineticEnergy()).value_in_unit(ENERGY_UNIT))
    return drift_fit(np.arange(2*period, steps+1, period), energies[1:], system.getNumParticles())


def dynamics(system, positions, work, switch, nve_steps=175000, compare_drift=False):
    ref = context(system, switch)
    ref.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(ref, maxIterations=500)
    x0 = ref.getState(positions=True).getPositions(asNumpy=True)
    del ref
    nvt = Path(work) / "nvt"
    nve = Path(work) / "nve"
    nvt.mkdir()
    nve.mkdir()
    # The temperature mean is noisier when the system has fewer degrees of freedom.
    dof = 3 * system.getNumParticles() - system.getNumConstraints() - 3
    nvt_steps = max(50000, 250 * math.ceil(600_000_000 / (250 * dof)))
    common = {"trajectoryperiod": 250}
    x, v = engine_run(system, x0, nvt, {"run": nvt_steps, "thermostat": True, "velocities": 300., **common}, switch)
    temp = np.array([float(row["Temperature (K)"]) for row in rows(nvt)])
    engine_run(system, x * u.angstrom, nve, {"run": nve_steps, "thermostat": False, **common}, switch, velocities=v)
    samples = rows(nve)[1:]
    slope, fluct = drift_fit([float(row["Step"]) for row in samples], [float(row["Total"]) for row in samples],
                             system.getNumParticles())
    ref = reference_nve(system, x * u.angstrom, v, switch, nve_steps, common["trajectoryperiod"]) if compare_drift else None
    return temp[len(temp) // 5:].mean(), slope, fluct, ref


def test_small_pairs():
    failures = []
    cases = [(name, "openmm") for name in CASES] + [("water_small_pme", "charmm"), ("water_small_pme", "none")]
    for name, switch in cases + [("water_small_rf_conducting", "openmm")]:
        conducting = name.endswith("_conducting")
        system, positions = fixture("water_small_rf" if conducting else name, switch)
        if conducting:
            # This approaches the conducting boundary, whose force is continuous at the cutoff.
            nb_force(system).setReactionFieldDielectric(1e6)
        compare_drift = (name == "water_small_rf" or switch == "none")
        with tempfile.TemporaryDirectory() as work:
            x, (force, energy) = stepzero(system, positions, work, switch)
            message = f"{name} {switch}: force {force:.4g}, energy {energy:.4g}"
            ok = force <= 5e-4 and energy <= 1e-3
            t, slope, fluct, ref = dynamics(system, x, work, switch, compare_drift=compare_drift)
            message += f", NVT {t:.2f} K, NVE drift {slope:+.5f}, fluctuation {fluct:.5f}"
            # Finite RF has a force jump and unswitched LJ has an energy jump. Check their integration drift
            # against double OpenMM from the same NVT state. Smooth interactions use the absolute limit.
            drift_delta = slope
            if ref is not None:
                message += f", OpenMM drift {ref[0]:+.5f}, fluctuation {ref[1]:.5f}"
                drift_delta -= ref[0]
            ok = ok and abs(t - 300.) <= 1. and abs(drift_delta) <= .02 and fluct <= .002
            for i in (0, 1):
                trial = Path(work) / f"deterministic{i}"
                trial.mkdir()
                g, h = snapshot(system, x, trial, switch, deterministic=True)
                if i == 0:
                    det_force, det_energy = g, h
                else:
                    ok = ok and np.array_equal(det_force, g) and det_energy == h
            print(message + (" PASS" if ok else " FAIL"), flush=True)
            if not ok:
                failures.append((name, switch))
    for n in (17, 49):
        with tempfile.TemporaryDirectory() as work:
            _, (f, e) = stepzero(*small_tile_fixture(n), work, "none")
        ok = f <= 5e-4 and e <= 1e-3
        print(f"tile edge with {n} atoms: force {f:.4g}, energy {e:.4g}" + (" PASS" if ok else " FAIL"), flush=True)
        if not ok:
            failures.append(("tile edge", n))
    assert not failures, f"small pair checks failed for {failures}"


if __name__ == "__main__":
    logging.getLogger("acemd").setLevel(logging.WARNING)
    test_small_pairs()
