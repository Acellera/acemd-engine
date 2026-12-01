"""Check the automatic rectangular BCC mesh against OpenMM PME on a CUDA GPU."""
import io
import logging
import tempfile

import numpy as np
import openmm as mm
from openmm import app, unit as u

from test_force_accuracy import engine_forces, relative_error


def water_box(lengths, waters=None):
    """Build a TIP3P box from OpenMM's equilibrated water model."""
    modeller = app.Modeller(app.Topology(), [])
    forcefield = app.ForceField("amber14/tip3p.xml")
    modeller.addSolvent(forcefield, boxSize=mm.Vec3(*lengths) * u.angstrom, neutralize=False)
    if waters is not None:
        residues = list(modeller.topology.residues())
        discard = np.random.default_rng(20261201).choice(len(residues), len(residues) - waters, replace=False)
        modeller.delete([residues[i] for i in discard])
    settings = dict(nonbondedMethod=app.PME, nonbondedCutoff=9 * u.angstrom, switchDistance=7.5 * u.angstrom,
                    constraints=app.HBonds, rigidWater=True, flexibleConstraints=True)
    return forcefield.createSystem(modeller.topology, **settings), modeller.positions, modeller.topology.getPeriodicBoxVectors()


def pme_forces(system, positions, tolerance, precision):
    copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for force in copy.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setEwaldErrorTolerance(tolerance)
    integrator = mm.VerletIntegrator(0.001)
    ctx = mm.Context(copy, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    ctx.setPositions(positions)
    if precision == "double":
        ctx.applyConstraints(1e-10)
    state = ctx.getState(getForces=True, getPositions=True)
    unit = u.kilocalorie_per_mole / u.angstrom
    return state.getPositions(asNumpy=True), state.getForces(asNumpy=True).value_in_unit(unit)


def test_bcc_anisotropic():
    system, positions, box = water_box((44, 44, 116))
    positions, ref = pme_forces(system, positions, 1e-6, "double")
    _, default = pme_forces(system, positions, 5e-4, "single")
    log = io.StringIO()
    logger = logging.getLogger("acemd")
    handler = logging.StreamHandler(log)
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with tempfile.TemporaryDirectory() as work:
            force = engine_forces(system, positions, box, work)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    error = relative_error(system, positions, force, ref)
    limit = relative_error(system, positions, default, ref)
    assert "BCC anisotropic selection" in log.getvalue(), log.getvalue()
    print(f"rectangular BCC relative RMS force error {error:.6g}, default PME {limit:.6g}")
    assert error <= limit, f"rectangular BCC force error {error:.6g} exceeds default PME {limit:.6g}"


if __name__ == "__main__":
    test_bcc_anisotropic()
