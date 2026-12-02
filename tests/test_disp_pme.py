"""Step zero forces and potential energy for the separate B-spline meshes."""
import csv
import io
import logging
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import openmm as mm
from openmm import app, unit as u

from test_force_accuracy import SYSTEMS, build, relative_error
from acemd_engine import Engine, run_settings, system_arrays


def small_water():
    box = tuple(mm.Vec3(*v) * u.angstrom for v in ((22, 0, 0), (0, 22, 0), (0, 0, 22)))
    field = app.ForceField("amber14/tip3p.xml")
    model = app.Modeller(app.Topology(), [])
    model.addSolvent(field, boxVectors=box)
    system = field.createSystem(model.topology, nonbondedMethod=app.PME, nonbondedCutoff=9 * u.angstrom,
                                switchDistance=7.5 * u.angstrom, constraints=app.HBonds, rigidWater=True)
    integrator = mm.VerletIntegrator(.002)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    context.setPositions(model.positions)
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=80)
    return system, context.getState(getPositions=True).getPositions(asNumpy=True), box


def engine_records(system, positions, box, order=0, deterministic=False):
    a = system_arrays(system)
    edges = np.asarray([v.value_in_unit(u.angstrom) for v in box], dtype=float)
    a.update(positions=np.asarray(positions.value_in_unit(u.angstrom)), box=edges.diagonal(),
             box_tilt=edges[[1, 2, 2], [0, 0, 1]], openmm_switch=1, seed=20327)
    a.update(run_settings(dict(run=0, stepzero=True, trajectoryperiod=1),
                          {"precision": "mixed", "deterministic": deterministic}))
    if order:
        # The engine takes the PME System record and selects dispersion Ewald separately.
        a.update(nonbonded_method=int(mm.NonbondedForce.PME), pmemode="bcc", ljpme=1, ljpme_order=order)
    else:
        a["pmemode"] = "openmm"
    return a


def measure(records, work):
    force_path = Path(work) / "forces.bin"
    with patch.dict(os.environ, {"ACEMD_DUMP_FORCES": str(force_path), "ACEMD_LJPME_SEPARATE": "1"}):
        engine = Engine()
        try:
            engine.set(dict(records, output_dir=str(work)))
            engine.initialize()
            engine.run()
            force = np.fromfile(force_path, np.float32).reshape(-1, 4)[:, :3].astype(float)
            with (Path(work) / "output.csv").open() as stream:
                energy = float(next(csv.DictReader(stream))["Potential"])
        finally:
            engine.close()
    return force, energy


def openmm_reference(system, positions):
    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for f in reference.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setEwaldErrorTolerance(1e-6)
    integrator = mm.VerletIntegrator(.001)
    context = mm.Context(reference, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    context.setPositions(positions)
    context.applyConstraints(1e-10)
    state = context.getState(getPositions=True, getForces=True, getEnergy=True)
    return (state.getPositions(asNumpy=True),
            state.getForces(asNumpy=True).value_in_unit(u.kilocalorie_per_mole / u.angstrom),
            state.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole))


def check(system, positions, box, modes, small=False):
    positions, ref_force, ref_energy = openmm_reference(system, positions)
    logger = logging.getLogger("acemd")
    old_level = logger.level
    for label, order, deterministic in modes:
        log = io.StringIO()
        handler = logging.StreamHandler(log)
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            with tempfile.TemporaryDirectory() as work:
                force, energy = measure(engine_records(system, positions, box, order, deterministic), work)
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
        lines = log.getvalue()
        mesh = "LJ-PME dispersion mesh" if order else "Coulomb PME mesh"
        assert any(mesh in line and f"B-spline order {order or 5}" in line for line in lines.splitlines())
        assert ("Deterministic force sums" in lines) == deterministic
        assert ("all-pairs kernel" in lines) == small
        err_force = relative_error(system, positions, force, ref_force)
        err_energy = abs(energy - ref_energy) / abs(ref_energy)
        print(f"{label}: force {err_force:.6g}, potential energy {err_energy:.6g}", flush=True)
        assert err_force <= 1e-3 and err_energy <= 1e-3, label


def test_disp_pme():
    system, positions, box = build(*SYSTEMS["dhfr"])
    check(system, positions, box, (("Coulomb order 5", 0, False), ("Deterministic order 5", 0, True)))
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setNonbondedMethod(mm.NonbondedForce.LJPME)
            f.setUseSwitchingFunction(False)
    check(system, positions, box, (("LJPME order 4", 4, False), ("LJPME order 5", 5, False)))
    check(*small_water(), (("Small periodic water", 0, False), ("Small deterministic water", 0, True)), small=True)


if __name__ == "__main__":
    test_disp_pme()
