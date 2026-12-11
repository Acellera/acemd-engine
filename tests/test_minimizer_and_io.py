"""Minimization, deterministic continuation, XTC, and short time step checks.

Run `python tests/test_minimizer_and_io.py` with OpenMM CUDA and the engine library.
"""

from contextlib import contextmanager
import csv
import logging
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import openmm as mm
import openmm.app as app
from openmm.app.internal.xtc_utils import read_xtc
import openmm.unit as u

from test_force_accuracy import ROOT, SYSTEMS, build, relative_error
from acemd_engine import Engine, read_engine_checkpoint, run_settings, system_arrays

SEED = 33017
FORCE_UNIT = u.kilocalorie_per_mole / u.angstrom
ENERGY_UNIT = u.kilocalorie_per_mole


@contextmanager
def environment(**changes):
    previous = {key: os.environ.get(key) for key in changes}
    try:
        os.environ.update(changes)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def box_matrix(system):
    return np.array([v.value_in_unit(u.angstrom) for v in system.getDefaultPeriodicBoxVectors()])


def engine_run(system, positions, work, settings, *, deterministic=False, checkpoint=None,
               velocities=None, forces=False):
    records = system_arrays(system)
    records.update(run_settings({"thermostattemperature": 300., "thermostatdamping": 5., **settings},
                                {"precision": "mixed", "deterministic": deterministic}))
    b = box_matrix(system)
    records.update(positions=np.asarray(positions.value_in_unit(u.angstrom)), box=np.diag(b).copy(),
                   box_tilt=[b[1, 0], b[2, 0], b[2, 1]], output_dir=str(work), temperature=300., seed=SEED)
    if velocities is not None:
        records["velocities"] = velocities
    if checkpoint is not None:
        records.update(checkpoint_step=checkpoint["step"], checkpoint_seed=checkpoint["seed"],
                       checkpoint_box=checkpoint["box"], checkpoint_tilt=checkpoint["tilt"],
                       checkpoint_positions=checkpoint["pos"], checkpoint_velocities=checkpoint["vel"],
                       checkpoint_images=checkpoint["images"])
    env = {"ACEMD_DUMP_FORCES": str(Path(work) / "forces.bin")} if forces else {}
    with environment(**env):
        engine = Engine()
        try:
            engine.set(records)
            engine.initialize()
            engine.run()
            return engine.state()
        finally:
            engine.close()


def read_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def read_coordinates(path, n):
    with Path(path).open("rb") as stream:
        assert np.fromfile(stream, np.int32, count=1).item() == n
        return np.fromfile(stream, np.float64).reshape(n, 3)


def test_minimizer():
    for name in ("dhfr", "tyk2"):
        system, positions, _ = build(*SYSTEMS[name])
        dx = np.random.default_rng(SEED).normal(0., .03, (system.getNumParticles(), 3))
        positions = positions + dx * u.angstrom
        with tempfile.TemporaryDirectory() as work, environment(MINIMIZATION_CSV_OUT="min.csv"):
            state = engine_run(system, positions, work, {"minimize": 30, "run": 0, "thermostat": False})
            rows = read_rows(Path(work) / "min.csv")
            energy = np.array([float(row["Potential"]) for row in rows])
            force = np.array([float(row["Max Force Comp"]) for row in rows])
            assert len(rows) == 30 and np.isfinite(energy).all() and np.isfinite(force).all(), name
            assert energy[-1] < energy[0] and force[-1] < force[0], name
            assert np.array_equal(read_coordinates(Path(work) / "minimized.coor", len(state[0])), state[0]), name
            print(f"minimization {name}: energy {energy[0]:.4f} to {energy[-1]:.4f}, "
                  f"maximum force component {force[0]:.4f} to {force[-1]:.4f} PASS", flush=True)


def water_system(triclinic=False, flexible=False):
    ff = app.ForceField("amber14/tip3p.xml")
    model = app.Modeller(app.Topology(), [])
    if triclinic:
        length = 2.7
        box = (mm.Vec3(length, 0, 0), mm.Vec3(length / 3, 2 * math.sqrt(2) * length / 3, 0),
               mm.Vec3(-length / 3, math.sqrt(2) * length / 3, math.sqrt(2 / 3) * length))
        model.addSolvent(ff, boxVectors=tuple(v * u.nanometer for v in box), neutralize=False)
    else:
        model.addSolvent(ff, boxSize=mm.Vec3(2.4, 2.4, 2.4) * u.nanometer, neutralize=False)
    system = ff.createSystem(model.topology, nonbondedMethod=app.PME, nonbondedCutoff=.9 * u.nanometer,
                             rigidWater=not flexible, constraints=None)
    return system, model.positions


def check_xtc(path, system, first, last, expected_steps, timestep):
    x, b, t, steps = read_xtc(os.fsencode(path))
    assert np.array_equal(steps, expected_steps), (path, steps)
    assert x.shape == (system.getNumParticles(), 3, len(steps))
    np.testing.assert_allclose(t, steps * timestep * .001, atol=1e-7, rtol=0.)
    expected_box = np.repeat((box_matrix(system) * .1)[:, :, None], len(steps), axis=2)
    np.testing.assert_allclose(b, expected_box, atol=1e-6, rtol=0.)
    error = max(np.max(np.abs(x[:, :, 0] - first * .1)), np.max(np.abs(x[:, :, -1] - last * .1)))
    assert error <= .00051, (path, error)
    return x, error


def test_checkpoint_and_xtc():
    for triclinic in (False, True):
        system, positions = water_system(triclinic)
        shift = box_matrix(system)[1] + box_matrix(system)[0]
        positions = positions + shift * u.angstrom
        common = {"trajectoryfile": "out.xtc", "trajectoryperiod": 10, "stepzero": True,
                  "timestep": 2., "thermostat": True}
        with tempfile.TemporaryDirectory() as work:
            whole, split = Path(work) / "whole", Path(work) / "split"
            whole.mkdir()
            split.mkdir()
            a = engine_run(system, positions, whole, {"run": 100, **common}, deterministic=True)
            halfway = engine_run(system, positions, split, {"run": 50, **common}, deterministic=True)
            cp = read_engine_checkpoint(split / "restart.chk")
            assert cp["step"] == 50 and cp["seed"] == SEED and np.any(cp["images"][:, :3] != 0)
            xhalf, errhalf = check_xtc(split / "out.xtc", system, positions.value_in_unit(u.angstrom), halfway[0],
                                       np.arange(0, 51, 10), 2.)
            b = engine_run(system, positions, split, {"run": 100, **common}, deterministic=True, checkpoint=cp)
            for i, key in enumerate(("positions", "velocities", "box", "tilt", "step")):
                assert np.array_equal(a[i], b[i]), (triclinic, key, np.max(np.abs(a[i] - b[i])))
            assert (whole / "restart.chk").read_bytes() == (split / "restart.chk").read_bytes(), triclinic
            w = read_rows(whole / "output.csv")
            s = read_rows(split / "output.csv")
            keys = ("Step", "Bond", "Angle", "Dihedral", "Non-bonded", "Potential", "Kinetic", "Total", "Temperature (K)")
            assert len(w) == len(s) == 11
            assert [[row[k] for k in keys] for row in w] == [[row[k] for k in keys] for row in s], triclinic
            first = positions.value_in_unit(u.angstrom)
            xw, errw = check_xtc(whole / "out.xtc", system, first, a[0], np.arange(0, 101, 10), 2.)
            xs, errs = check_xtc(split / "out.xtc", system, first, b[0], np.arange(0, 101, 10), 2.)
            assert np.array_equal(xw, xs) and np.array_equal(xs[:, :, :6], xhalf)
            error = max(errw, errs, errhalf)
            # Run to each remaining observation independently to check all compressed frames.
            for step in (10, 20, 30, 40, 60, 70, 80, 90):
                frame = Path(work) / f"frame-{step}"
                frame.mkdir()
                state = engine_run(system, positions, frame, {"run": step, **common}, deterministic=True)
                error = max(error, np.max(np.abs(xs[:, :, step // 10] - state[0] * .1)))
            assert error <= .00051, (triclinic, error)
            print(f"restart and XTC {'triclinic' if triclinic else 'orthorhombic'}: "
                  f"100 steps, {len(s)} frames, maximum coordinate error {error:.7g} nm PASS", flush=True)


def flexible_dhfr():
    top, pdb = SYSTEMS["dhfr"]
    coordinates = app.PDBFile(str(Path(ROOT) / pdb))
    topology = app.AmberPrmtopFile(str(Path(ROOT) / top), periodicBoxVectors=coordinates.topology.getPeriodicBoxVectors())
    system = topology.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=.9 * u.nanometer,
                                   switchDistance=.75 * u.nanometer, constraints=None, rigidWater=False)
    return system, coordinates.positions


def check_dynamics(name, system, positions, dt):
    # Use the same Gaussian PME model for the reference validation. The short-step
    # dynamics can use the System's usual PME tolerance.
    comparison = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = next(f for f in comparison.getForces() if isinstance(f, mm.NonbondedForce))
    nb.setEwaldErrorTolerance(1e-6)
    integrator = mm.VerletIntegrator(dt * u.femtosecond)
    ref = mm.Context(comparison, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    ref.setPositions(positions)
    ref.applyConstraints(1e-10)
    s = ref.getState(positions=True, forces=True, energy=True)
    x = s.getPositions(asNumpy=True)
    fref = s.getForces(asNumpy=True).value_in_unit(FORCE_UNIT)
    eref = s.getPotentialEnergy().value_in_unit(ENERGY_UNIT)
    mm.LocalEnergyMinimizer.minimize(ref, maxIterations=100)
    relaxed = ref.getState(positions=True).getPositions(asNumpy=True)
    del ref
    with tempfile.TemporaryDirectory() as work, environment(ACEMD_OPENMM_SWITCH="1", ACEMD_PMEMODE="openmm"):
        e0, nvt, nve = (Path(work) / phase for phase in ("step0", "nvt", "nve"))
        for p in (e0, nvt, nve):
            p.mkdir()
        engine_run(comparison, x, e0, {"run": 0, "stepzero": True, "timestep": dt}, forces=True)
        f = np.fromfile(e0 / "forces.bin", np.float32).reshape(-1, 4)[:, :3]
        e = float(read_rows(e0 / "output.csv")[0]["Potential"])
        ef, ee = relative_error(system, x, f, fref), abs(e - eref) / abs(eref)
        common = {"trajectoryperiod": 250, "timestep": dt}
        a, v, *_ = engine_run(system, relaxed, nvt, {"run": 75000, "thermostat": True, **common})
        t = [float(row["Temperature (K)"]) for row in read_rows(nvt / "output.csv")]
        temperature = np.mean(t[len(t) // 5:])
        engine_run(system, a * u.angstrom, nve, {"run": 150000, "thermostat": False, **common}, velocities=v)
        rows = read_rows(nve / "output.csv")[1:]
        time = np.array([int(row["Step"]) for row in rows]) * dt * 1e-6
        energy = np.array([float(row["Total"]) for row in rows]) / len(a)
        slope, intercept = np.polyfit(time, energy, 1)
        fluctuation = np.std(energy - (slope * time + intercept))
    print(f"{name} {dt:g} fs: force error {ef:.5g}, energy error {ee:.5g}, NVT {temperature:.3f} K, "
          f"NVE drift {slope:+.6f}, fluctuation {fluctuation:.6f}", flush=True)
    assert ef <= 1e-3 and ee <= 1e-3, name
    assert abs(temperature - 300.) <= 1. and abs(slope) <= .02 and fluctuation <= .002, name


def test_flexible_and_short_steps():
    check_dynamics("flexible TIP3P", *water_system(flexible=True), 1.)
    check_dynamics("flexible DHFR", *flexible_dhfr(), 1.)
    system, positions, _ = build(*SYSTEMS["dhfr"])
    check_dynamics("constrained DHFR", system, positions, .5)


if __name__ == "__main__":
    logging.getLogger("acemd").setLevel(logging.WARNING)
    test_minimizer()
    test_checkpoint_and_xtc()
    test_flexible_and_short_steps()
