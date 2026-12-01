"""Monte Carlo barostat physics, trial energy, and rejected-state checks.

Run with python tests/test_barostat.py on a GPU with the ACEMD library and
OpenMM CUDA. Use --case to select individual checks.
"""
import argparse
import csv
import logging
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
import openmm as mm
from openmm import unit as u

from test_force_accuracy import SYSTEMS, build
from acemd_engine import Engine, read_engine_checkpoint, run_settings, system_arrays

TEMPERATURE = 300.0
PRESSURE = 1.0
FREQUENCY = 25
SEED = 20261201
MODES = ("iso", "anisotropic", "constratio", "constxy")
WARMUP = 10000
SAMPLES = 30
PERIOD = 500


def engine_run(system, positions, box, directory, steps, period, mode=None, **options):
    directory.mkdir()
    edges = np.asarray([v.value_in_unit(u.angstrom) for v in box])
    records = dict(system_arrays(system), positions=positions.value_in_unit(u.angstrom),
                   box=edges.diagonal(), box_tilt=edges[(1, 2, 2), (0, 0, 1)],
                   temperature=TEMPERATURE, seed=SEED, output_dir=str(directory))
    settings = dict(run=steps, timestep=4., thermostat=True, thermostatdamping=1.,
                    thermostattemperature=TEMPERATURE, trajectoryperiod=period,
                    trajectoryfile="positions.dcd", barostat=mode is not None, barostatpressure=PRESSURE)
    if mode in MODES[1:]:
        settings["barostat" + mode] = True
    deterministic = options.pop("deterministic", False)
    precision = options.pop("precision", "single")
    settings.update(options)
    records.update(run_settings(settings, {"precision": precision, "deterministic": deterministic}))

    lines = []

    class Collect(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    logger = logging.getLogger("acemd")
    level = logger.level
    logger.setLevel(logging.INFO)
    handler = Collect()
    logger.addHandler(handler)
    engine = Engine()
    try:
        engine.set(records)
        engine.initialize()
        engine.run()
        state = engine.state()
    finally:
        engine.close()
        logger.removeHandler(handler)
        logger.setLevel(level)
    with (directory / "output.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    assert state[-1] == steps
    assert all(np.isfinite(v).all() for v in state[:-1])
    assert not any("failed for" in line and "constraints" in line for line in lines), lines
    assert all(math.isfinite(float(row[k])) for row in samples for k in ("Potential", "Kinetic", "Total"))
    return state, samples, lines


def acceptance(lines, steps):
    summary = next(line for line in lines if line.startswith("# Barostat: "))
    accepted, attempted = map(int, re.search(r"(\d+) of (\d+) moves accepted", summary).groups())
    assert attempted == steps // FREQUENCY, summary
    return accepted, attempted


def dcd_axes(path, atoms):
    """Read the three axis lengths from the ACEMD unit cell records."""
    axes = []
    with path.open("rb") as stream:
        for _ in range(3):
            (length,) = struct.unpack("=i", stream.read(4))
            stream.seek(length + 4, os.SEEK_CUR)
        while size := stream.read(4):
            assert struct.unpack("=i", size) == (48,)
            cell = struct.unpack("=6d", stream.read(48))
            assert struct.unpack("=i", stream.read(4)) == (48,)
            axes.append([cell[i] for i in (0, 2, 5)])
            stream.seek(3 * (4 * atoms + 8), os.SEEK_CUR)
    return np.asarray(axes)


def openmm_samples(system, positions, box, mode):
    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    if mode == "iso":
        barostat = mm.MonteCarloBarostat(PRESSURE, TEMPERATURE, FREQUENCY)
    elif mode == "constratio":
        barostat = mm.MonteCarloMembraneBarostat(PRESSURE, 0., TEMPERATURE,
                                                mm.MonteCarloMembraneBarostat.XYIsotropic,
                                                mm.MonteCarloMembraneBarostat.ZFree, FREQUENCY)
    else:
        # Only the Z axis may move in the constant XY ensemble.
        xy = mode == "anisotropic"
        barostat = mm.MonteCarloAnisotropicBarostat(mm.Vec3(*([PRESSURE] * 3)), TEMPERATURE,
                                                   xy, xy, True, FREQUENCY)
    barostat.setRandomNumberSeed(SEED)
    reference.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(TEMPERATURE, 1.0, 0.004)
    integrator.setRandomNumberSeed(SEED)
    integrator.setConstraintTolerance(1e-6)
    context = mm.Context(reference, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    context.setPeriodicBoxVectors(*box)
    context.setPositions(positions)
    context.applyConstraints(1e-6)
    context.setVelocitiesToTemperature(TEMPERATURE, SEED)
    dof = 3 * system.getNumParticles() - system.getNumConstraints()
    if any(isinstance(force, mm.CMMotionRemover) for force in system.getForces()):
        dof -= 3
    integrator.step(WARMUP)
    axes, temperatures = [], []
    for _ in range(SAMPLES):
        integrator.step(PERIOD)
        state = context.getState(getEnergy=True)
        a = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.angstrom)
        axes.append(np.diag(a))
        temperatures.append((2 * state.getKineticEnergy() / (dof * u.MOLAR_GAS_CONSTANT_R)).value_in_unit(u.kelvin))
        assert math.isfinite(state.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole))
    return np.asarray(axes), np.asarray(temperatures)


def ensemble(mode, work):
    system, positions, box = build(*SYSTEMS["dhfr_ortho"])
    steps = WARMUP + PERIOD * SAMPLES
    state, rows, lines = engine_run(system, positions, box, work, steps, PERIOD, mode)
    accepted, attempted = acceptance(lines, steps)
    assert 0.20 <= accepted / attempted <= 0.80, (mode, accepted, attempted)
    if mode == "iso":
        assert any("BCC" in line and "mesh" in line.lower() for line in lines), lines
    else:
        assert any("prolate" in line.lower() for line in lines), lines
        assert not any("BCC" in line and "mesh" in line.lower() for line in lines), lines
    all_axes = dcd_axes(work / "positions.dcd", system.getNumParticles())
    assert len(all_axes) == len(rows) and len(rows) == steps // PERIOD
    axes = all_axes[-SAMPLES:]
    ref_axes, ref_temps = openmm_samples(system, positions, box, mode)
    initial = np.diag([v.value_in_unit(u.angstrom) for v in box])
    box_history = np.vstack((all_axes, state[2]))  # includes the move after the last report
    if mode == "constxy":
        np.testing.assert_array_equal(box_history[:, :2], np.broadcast_to(initial[:2], box_history[:, :2].shape))
    elif mode in ("iso", "constratio"):
        ratios = box_history / initial
        width = 3 if mode == "iso" else 2
        np.testing.assert_allclose(ratios[:, :width], np.broadcast_to(ratios[:, :1], (len(ratios), width)),
                                   rtol=2e-12, atol=0)
    assert np.all(np.ptp(axes, axis=0) / axes.mean(axis=0) < .035), axes

    temps = np.array([float(row["Temperature (K)"]) for row in rows[-SAMPLES:]])
    vol = np.array([float(row["Volume (A^3)"]) for row in rows[-SAMPLES:]])
    density = np.array([float(row["Density (g/cm^3)"]) for row in rows[-SAMPLES:]])
    np.testing.assert_allclose(np.prod(axes, axis=1), vol, rtol=0, atol=.0051)
    ref_vol = ref_axes.prod(axis=1)
    mass = sum(system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles()))
    ref_density = mass * 1.66053906660 / ref_vol
    assert abs(temps.mean() - TEMPERATURE) < 2.0, temps
    assert abs(temps.mean() - ref_temps.mean()) < 2.0, (temps, ref_temps)
    np.testing.assert_allclose(axes.mean(axis=0), ref_axes.mean(axis=0), rtol=.02, atol=0)
    assert abs(vol.mean() / ref_vol.mean() - 1) < .015, (vol, ref_vol)
    assert abs(density.mean() - ref_density.mean()) < .015, (density, ref_density)
    print(f"PASS {mode}. Accepted {accepted}/{attempted}. Temperature {temps.mean():.3f}/{ref_temps.mean():.3f} K. "
          f"Volume {vol.mean():.3f}/{ref_vol.mean():.3f} A^3. Density {density.mean():.5f}/{ref_density.mean():.5f} g/cm^3. "
          f"Mean axes {axes.mean(axis=0).round(4)}/{ref_axes.mean(axis=0).round(4)} A.", flush=True)


def first_proposal():
    """SplitMix64 volume variate and Metropolis variate for the first move."""
    mask = (1 << 64) - 1
    increment = 0x9E3779B97F4A7C15
    state = SEED ^ increment

    def uniform():
        nonlocal state
        state = (state + increment) & mask
        x = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return ((x ^ (x >> 31)) >> 11) * 2.**-53

    return 0.01 * (2 * uniform() - 1), uniform()


def trial_and_rollback(work):
    # A neutral dimer and an LJ atom in the deterministic all-pairs path.
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(nb.CutoffPeriodic)
    nb.setCutoffDistance(.9)
    nb.setUseDispersionCorrection(False)
    for _ in range(3):
        system.addParticle(12.)
        nb.addParticle(0., .3, .3)
    nb.addException(0, 1, 0., .3, 0.)
    system.addForce(nb)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, .2, 40.)
    system.addForce(bond)
    box = tuple(mm.Vec3(*v) * u.angstrom for v in np.eye(3) * 24)
    system.setDefaultPeriodicBoxVectors(*box)
    positions = np.array([[-2., 0., 0.], [0., 0., 0.], [3.7, 0., 0.]]) * u.angstrom
    settings = dict(deterministic=True, trajforcefile="forces.dcd")
    before, _, _ = engine_run(system, positions, box, work / "before", 25, 1, **settings)
    checkpoint = read_engine_checkpoint(work / "before" / "restart.chk")
    x, L = checkpoint["pos"], checkpoint["box"]
    dvr, uniform = first_proposal()
    volume = math.prod(L)
    dv = volume * dvr
    scale = np.cbrt(1.0 + dvr)
    shift_factor = np.float32(scale) - np.float32(1)
    shift = np.empty(x.shape, dtype=np.float32)
    shift[:2] = shift_factor * x[:2].sum(axis=0).astype(np.float32) * np.float32(.5)
    shift[2] = shift_factor * x[2].astype(np.float32)
    trial_x = x.astype(np.float32) + shift

    trial_box = tuple(mm.Vec3(*v) * u.angstrom for v in np.diag(L * scale))
    reference = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    reference.setPositions(x * u.angstrom)
    old = reference.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
    reference.setPeriodicBoxVectors(*trial_box)
    reference.setPositions(trial_x * u.angstrom)
    new = reference.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)

    # The first move is controlled by one uniform variate. Bracket the
    # pressure at which its decision changes to measure its trial energy.
    kt = 0.001987191 * TEMPERATURE
    pv = 1.4393264316e-5 * dv
    threshold = (-kt * math.log(uniform) + 2 * kt * math.log1p(dvr) - (new - old)) / pv
    precision = 1e-6  # kcal/mol in delta U
    accepted, _, lines = engine_run(system, positions, box, work / "accept", 25, 1, "iso",
                                    barostatpressure=threshold - precision / pv, **settings)
    assert acceptance(lines, 25) == (1, 1)
    np.testing.assert_allclose(accepted[2], L * scale, rtol=1e-14)
    trial_unwrapped = trial_x + checkpoint["images"][:, :3] * (L * scale).astype(np.float32)
    np.testing.assert_allclose(accepted[0], trial_unwrapped, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(accepted[1], before[1])

    reject_pressure = threshold + precision / pv
    rejected, _, lines = engine_run(system, positions, box, work / "reject", 25, 1, "iso",
                                    barostatpressure=reject_pressure, **settings)
    assert acceptance(lines, 25) == (0, 1)
    for actual, expected in zip(rejected, before):
        np.testing.assert_array_equal(actual, expected)
    reference_after, _, _ = engine_run(system, positions, box, work / "reference-after", 26, 1, **settings)
    reject_after, _, lines = engine_run(system, positions, box, work / "reject-after", 26, 1, "iso",
                                       barostatpressure=reject_pressure, **settings)
    assert acceptance(lines, 26) == (0, 1)
    for actual, expected in zip(reject_after, reference_after):
        np.testing.assert_array_equal(actual, expected)
    for quantity in ("positions", "forces"):
        assert (work / "reference-after" / f"{quantity}.dcd").read_bytes() == (
            work / "reject-after" / f"{quantity}.dcd").read_bytes()
    print(f"PASS trial and rollback. Full recomputation delta {new - old:+.9f} kcal/mol. "
          f"Decision bracket ±{precision:g} kcal/mol. Exact state and forces through step 26.", flush=True)


def rebuild(work):
    system, positions, box = build(*SYSTEMS["dhfr_ortho"])
    work.mkdir()
    forced = os.environ.get("ACEMD_DEBUG_FORCE_REBUILD") == "2"
    for mode in ("iso", "anisotropic"):
        precision = "mixed" if forced else "single"
        _, _, lines = engine_run(system, positions, box, work / mode, 150, 25, mode, precision=precision)
        accepted, attempted = acceptance(lines, 150)
        count = sum("rebuilding the cell grid" in line for line in lines)
        if forced:
            assert count == 2 * attempted - accepted, (count, accepted, attempted)
            print(f"PASS {mode} {precision} precision cell rebuild stress. "
                  f"{count} replacements in {attempted} attempts.", flush=True)
        else:
            assert accepted < attempted, (accepted, attempted)
            print(f"PASS {mode} pair coverage across {attempted - accepted} rejected moves.", flush=True)


def test_barostat_ensembles():
    with tempfile.TemporaryDirectory() as work:
        for mode in MODES:
            ensemble(mode, Path(work) / mode)


def test_barostat_trial_energy_and_rollback():
    with tempfile.TemporaryDirectory() as work:
        trial_and_rollback(Path(work))


def test_barostat_rebuild():
    env = dict(os.environ, ACEMD_NB_CHECK_COVER="1")
    env.pop("ACEMD_DEBUG_FORCE_REBUILD", None)
    command = [sys.executable, __file__, "--case", "rebuild-child"]
    subprocess.run(command, env=env, check=True)
    # The engine reads the rebuild switch when it first changes a box.
    subprocess.run(command, env=dict(env, ACEMD_DEBUG_FORCE_REBUILD="2"), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*MODES, "trial", "rebuild", "rebuild-child"))
    case = parser.parse_args().case
    if case in MODES:
        with tempfile.TemporaryDirectory() as work:
            ensemble(case, Path(work) / case)
    elif case == "rebuild-child":
        with tempfile.TemporaryDirectory() as work:
            rebuild(Path(work) / "rebuild")
    else:
        if case is None:
            test_barostat_ensembles()
        if case in (None, "trial"):
            test_barostat_trial_energy_and_rollback()
        if case in (None, "rebuild"):
            test_barostat_rebuild()
