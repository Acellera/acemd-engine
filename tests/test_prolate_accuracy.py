"""Step-zero force accuracy for a cutoff that selects Prolate ESP."""

import tempfile

import openmm as mm
import openmm.unit as u

from test_force_accuracy import SYSTEMS, TOLERANCE, build, engine_forces, relative_error


def test_prolate_force_accuracy():
    system, positions, box = build(*SYSTEMS["tyk2"])
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setCutoffDistance(10 * u.angstrom)
            force.setEwaldErrorTolerance(1e-6)

    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    context.setPeriodicBoxVectors(*box)
    context.setPositions(positions)
    force = context.getState(getForces=True).getForces(asNumpy=True)
    reference = force.value_in_unit(u.kilocalorie_per_mole / u.angstrom)
    del context

    with tempfile.TemporaryDirectory() as work:
        force = engine_forces(system, positions, box, work)
    error = relative_error(system, positions, force, reference)
    print(f"TYK2 10 A Prolate ESP relative RMS force error {error:.2e}", flush=True)
    assert error <= TOLERANCE
