"""Generalized Born force, energy, and dynamics checks on an RTX CUDA GPU.

Run with `python tests/test_gb.py`. The fixtures use Amber14 and protein atoms
from the repository PDBs. OpenMM runs the same System in double precision.
"""

import csv
import logging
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

MODELS = ("hct", "obc1", "obc2")
FIXTURES = {"peptide": "dhfr.pdb", "dhfr": "dhfr.pdb", "bace": "bace.pdb"}
FORCE_UNIT = u.kilocalorie_per_mole / u.angstrom
ENERGY_UNIT = u.kilocalorie_per_mole
SEED = 28179
ACCURACY_LIMITS = (1e-4, 1e-3, 1e-4, 1e-4)


def protein(name):
    pdb = app.PDBFile(str(Path(ROOT) / "inputs" / FIXTURES[name]))
    model = app.Modeller(pdb.topology, pdb.positions)
    residues = [r for r in model.topology.residues() if {"N", "CA", "C"} <= {a.name for a in r.atoms()}]
    if name == "peptide":
        residues = residues[:12]
    model.delete(set(model.topology.residues()) - set(residues))
    model.topology.setPeriodicBoxVectors(None)
    end = {a.name: a for a in list(model.topology.residues())[-1].atoms()}
    if "OXT" not in end:
        # Put the missing terminal oxygen in the CA-C-O plane, opposite O about the CA-C axis.
        positions = model.positions.value_in_unit(u.nanometer)
        ca, c, o = (np.array(positions[end[a].index]) for a in ("CA", "C", "O"))
        axis = (ca - c) / np.linalg.norm(ca - c)
        bond = o - c
        oxygen = model.topology.addAtom("OXT", app.element.oxygen, end["C"].residue)
        model.topology.addBond(end["C"], oxygen)
        model.positions.append(mm.Vec3(*(c + 2 * np.dot(bond, axis) * axis - bond)) * u.nanometer)
    return model


def fixture(name, gb_model, cutoff, surface):
    model = protein(name)
    ff = app.ForceField("amber14-all.xml", f"implicit/{gb_model}.xml")
    random.seed(SEED)
    model.addHydrogens(ff, platform=mm.Platform.getPlatformByName("Reference"))
    settings = {"constraints": app.HBonds, "rigidWater": False, "removeCMMotion": False,
                "hydrogenMass": 3.024 * u.dalton, "sasaMethod": "ACE" if surface else None}
    if cutoff:
        settings.update(nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=cutoff * u.nanometer)
    system = ff.createSystem(model.topology, **settings)
    return system, model.positions


def native_obc2():
    system, positions = fixture("peptide", "obc2", None, True)
    index = next(i for i, f in enumerate(system.getForces()) if isinstance(f, mm.CustomGBForce))
    custom = system.getForce(index)
    native = mm.GBSAOBCForce()
    native.setSurfaceAreaEnergy(28.3919551 / (4 * np.pi))
    for i in range(custom.getNumParticles()):
        q, offset_radius, scaled_radius = custom.getParticleParameters(i)
        native.addParticle(q, offset_radius + 0.009, scaled_radius / offset_radius)
    system.removeForce(index)
    system.addForce(native)
    return system, positions


def reference(system, dt_fs=2., precision="double"):
    integrator = mm.VerletIntegrator(dt_fs * u.femtosecond)
    integrator.setConstraintTolerance(1e-10 if precision == "double" else 1e-6)
    return mm.Context(system, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})


def engine_run(system, positions, work, settings, velocities=None, forces=False):
    records = system_arrays(system)
    records["positions"] = np.asarray(positions.value_in_unit(u.angstrom))
    records["output_dir"] = str(work)
    records["temperature"] = 300.
    records["seed"] = SEED
    if velocities is not None:
        records["velocities"] = velocities
    records.update(run_settings({"thermostattemperature": 300., "thermostatdamping": 1.,
                                 **settings}, {"precision": "mixed"}))
    dump = Path(work) / "forces.bin"
    previous = os.environ.get("ACEMD_DUMP_FORCES")
    if forces:
        os.environ["ACEMD_DUMP_FORCES"] = str(dump)
    engine = Engine()
    try:
        engine.set(records)
        engine.initialize()
        engine.run()
        return engine.state()[:2]
    finally:
        engine.close()
        if forces:
            if previous is None:
                os.environ.pop("ACEMD_DUMP_FORCES")
            else:
                os.environ["ACEMD_DUMP_FORCES"] = previous


def rows(work):
    with (Path(work) / "output.csv").open() as stream:
        return list(csv.DictReader(stream))


def equilibrated(system, positions):
    context = reference(system)
    context.setPositions(positions)
    context.applyConstraints(1e-10)
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=500)
    return context.getState(positions=True).getPositions(asNumpy=True)


def stepzero(system, positions, work):
    n = system.getNumParticles()
    context = reference(system)
    context.setPositions(positions)
    context.applyConstraints(1e-10)
    state = context.getState(positions=True, forces=True, energy=True)
    x = state.getPositions(asNumpy=True)
    ref_force = state.getForces(asNumpy=True).value_in_unit(FORCE_UNIT)
    ref_energy = state.getPotentialEnergy().value_in_unit(ENERGY_UNIT)
    gb = next(f for f in system.getForces() if isinstance(f, (mm.CustomGBForce, mm.GBSAOBCForce)))
    # Use a separate context after moving GB into its own force group.
    original_group = gb.getForceGroup()
    gb.setForceGroup(1)
    try:
        context = reference(system)
        context.setPositions(x)
        gb_state = context.getState(energy=True, forces=True, groups={1})
        ref_gb = gb_state.getPotentialEnergy().value_in_unit(ENERGY_UNIT)
        ref_gb_force = gb_state.getForces(asNumpy=True).value_in_unit(FORCE_UNIT)
    finally:
        gb.setForceGroup(original_group)
    engine_run(system, x, work, {"run": 0, "stepzero": True, "thermostat": False, "trajectoryperiod": 1}, forces=True)
    f = np.fromfile(Path(work) / "forces.bin", np.float32).reshape(n, 4)[:, :3]
    e = rows(work)[0]
    # The energy table is rounded to 0.01 kcal/mol.
    potential_error = abs(float(e["Potential"]) - ref_energy) / abs(ref_energy)
    gb_energy_error = abs(float(e["Implicit"]) - ref_gb) / abs(ref_gb)
    force_error = relative_error(system, x, f, ref_force)

    gas = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    gas.removeForce(next(i for i, f in enumerate(gas.getForces()) if isinstance(f, (mm.CustomGBForce, mm.GBSAOBCForce))))
    with tempfile.TemporaryDirectory(dir=work) as vacuum_work:
        engine_run(gas, x, vacuum_work, {"run": 0, "stepzero": True, "thermostat": False,
                                         "trajectoryperiod": 1}, forces=True)
        vacuum_force = np.fromfile(Path(vacuum_work) / "forces.bin", np.float32).reshape(n, 4)[:, :3]
    gb_force_error = relative_error(system, x, f - vacuum_force, ref_gb_force)
    return x, (force_error, potential_error, gb_force_error, gb_energy_error)


def dynamics(system, positions, work, nvt_steps, nve_steps, dt=2.):
    nvt = Path(work) / "nvt"
    nve = Path(work) / "nve"
    nvt.mkdir()
    nve.mkdir()
    common = {"trajectoryperiod": 100, "timestep": dt}
    x, v = engine_run(system, positions, nvt, {"run": nvt_steps, "thermostat": True,
                                                "velocities": 300., **common})
    temperature = np.array([float(row["Temperature (K)"]) for row in rows(nvt)])
    engine_run(system, x * u.angstrom, nve, {"run": nve_steps, "thermostat": False, **common}, velocities=v)
    energy_rows = rows(nve)[1:]
    time = np.array([float(row["Step"]) for row in energy_rows]) * dt * 1e-6
    energy = np.array([float(row["Total"]) for row in energy_rows]) / system.getNumParticles()
    slope, intercept = np.polyfit(time, energy, 1)
    return temperature[len(temperature) // 5:].mean(), slope, np.std(energy - (slope * time + intercept))


def check():
    bad = []
    for gb_model in MODELS:
        for cutoff, surface in ((None, True), (2., True), (None, False), (2., False)):
            system, positions = fixture("dhfr", gb_model, cutoff, surface)
            with tempfile.TemporaryDirectory() as work:
                x, errors = stepzero(system, positions, work)
                result = dynamics(system, equilibrated(system, x), work, 25000, 175000) if surface else None
            message = (f"{gb_model} cutoff={cutoff} surface={surface}: force {errors[0]:.3g}, "
                       f"potential {errors[1]:.3g}, GB force {errors[2]:.3g}, GB energy {errors[3]:.3g}")
            ok = all(v <= limit for v, limit in zip(errors, ACCURACY_LIMITS))
            if result is not None:
                temperature, slope, fluctuation = result
                message += f", NVT {temperature:.2f} K, NVE drift {slope:+.4f}, fluctuation {fluctuation:.4f}"
                ok = ok and abs(temperature - 300.) <= 1. and abs(slope) <= .02 and fluctuation <= .002
            print(message, flush=True)
            if not ok:
                bad.append((gb_model, cutoff, surface))
    with tempfile.TemporaryDirectory() as work:
        _, errors = stepzero(*native_obc2(), work)
    print(f"GBSAOBCForce: force {errors[0]:.3g}, potential {errors[1]:.3g}, "
          f"GB force {errors[2]:.3g}, GB energy {errors[3]:.3g}", flush=True)
    if not all(v <= limit for v, limit in zip(errors, ACCURACY_LIMITS)):
        bad.append("GBSAOBCForce")
    assert not bad, f"GB verification failed for {bad}"


def test_gb():
    check()


if __name__ == "__main__":
    logging.getLogger("acemd").setLevel(logging.WARNING)
    check()
