"""Triclinic NT forces and potential energy against converged CUDA PME."""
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

from test_force_accuracy import relative_error
from acemd_engine import Engine, run_settings, system_arrays


def test_triclinic():
    # The reduced primitive vectors have a truncated octahedral Voronoi cell.
    w = 43.0
    box = tuple(mm.Vec3(*v)*u.angstrom for v in (
        (w, 0, 0), (w/3, 2*np.sqrt(2)*w/3, 0),
        (-w/3, np.sqrt(2)*w/3, np.sqrt(6)*w/3)))
    field = app.ForceField("amber14/tip3p.xml")
    model = app.Modeller(app.Topology(), [])
    model.addSolvent(field, boxVectors=box)
    system = field.createSystem(model.topology, nonbondedMethod=app.PME,
        nonbondedCutoff=9*u.angstrom, switchDistance=7.5*u.angstrom,
        constraints=app.HBonds, rigidWater=True)
    platform = mm.Platform.getPlatformByName("CUDA")
    integrator = mm.VerletIntegrator(.002)
    context = mm.Context(system, integrator, platform, {"Precision": "mixed"})
    context.setPositions(model.positions)
    # Remove close contacts at the seams of the solvent box.
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=80)
    positions = context.getState(getPositions=True).getPositions(asNumpy=True)
    del context

    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for f in reference.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setEwaldErrorTolerance(1e-6)
    ref_integrator = mm.VerletIntegrator(.001)
    context = mm.Context(reference, ref_integrator, platform, {"Precision": "double"})
    context.setPositions(positions)
    context.applyConstraints(1e-10)
    state = context.getState(getPositions=True, getForces=True, getEnergy=True)
    positions = state.getPositions(asNumpy=True)
    unit = u.kilocalorie_per_mole
    ref_force = state.getForces(asNumpy=True).value_in_unit(unit/u.angstrom)
    ref_energy = state.getPotentialEnergy().value_in_unit(unit)
    del context

    log = io.StringIO()
    handler = logging.StreamHandler(log)
    logger = logging.getLogger("acemd")
    level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    with tempfile.TemporaryDirectory() as work:
        edges = np.asarray([v.value_in_unit(u.angstrom) for v in box])
        data = system_arrays(system)
        data.update(positions=positions.value_in_unit(u.angstrom), box=edges.diagonal(),
                    box_tilt=edges[[1, 2, 2], [0, 0, 1]], output_dir=work)
        data.update(run_settings(dict(run=0, stepzero=True, trajectoryperiod=1, thermostat=False),
                                 {"precision": "mixed"}))
        out = Path(work)
        force_path = out/"forces.bin"
        engine = Engine()
        try:
            with patch.dict(os.environ, {"ACEMD_DUMP_FORCES": str(force_path)}):
                engine.set(data)
                engine.initialize()
                engine.run()
            force = np.fromfile(force_path, np.float32).reshape(-1,4)[:, :3]
            with (out/"output.csv").open() as stream:
                energy = float(next(csv.DictReader(stream))["Potential"])
        finally:
            engine.close()
            logger.removeHandler(handler)
            logger.setLevel(level)

    assert "Nonbonded (triclinic NT cells)" in log.getvalue(), log.getvalue()
    force_error = relative_error(system, positions, force, ref_force)
    energy_error = abs(energy-ref_energy)/abs(ref_energy)
    print(f"Triclinic NT force error {force_error:.6g}, potential energy error {energy_error:.6g}")
    assert force_error <= 1e-3
    assert energy_error <= 1e-3


if __name__ == "__main__":
    test_triclinic()
