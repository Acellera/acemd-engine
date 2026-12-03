"""Step-0 force accuracy of the engine's default settings against converged PME.

For each system the OpenMM System is built with PME, a 9 A cutoff, the LJ switch from 7.5 A, bonds to hydrogen
constrained, rigid water and hydrogen masses of 4.032 amu (water excepted). The engine computes the step-0 forces
with its default mesh (ACEMD_DUMP_FORCES, through the engine library), and they are compared with OpenMM (CUDA,
mixed precision, PME tolerance 1e-6). Force components along the constraints are removed first: they do not act on
the dynamics, and the engine treats the intramolecular terms of rigid groups differently. The relative RMS error
must be at most 1e-3 (OpenMM's own default PME, tolerance 5e-4, gives about 5e-4).

usage: python tests/test_force_accuracy.py [systems]   (needs a GPU, build/libacemd5.so or $ACEMD_LIBRARY, OpenMM
with CUDA, scipy). ACEMD_TEST_FASTMODE=1 checks the fastmode defaults.
The tests read the System and its state from inputs/<name>.system.xml.gz and inputs/<name>.state.xml.gz;
`python tests/test_force_accuracy.py --write-inputs [systems]` writes them from the prmtop and PDB (no GPU needed).
"""
import argparse
import gzip
import math
import os
import sys
import tempfile

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import scipy.sparse as sp
import scipy.sparse.linalg as spl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOLERANCE = 1e-3
SYSTEMS = {
    "dhfr": ("inputs/dhfr.prmtop", "inputs/dhfr.pdb"),
    "dhfr_ortho": ("inputs/dhfr_ortho.prmtop", "inputs/dhfr_ortho.pdb"),
    "tyk2": ("inputs/tyk2.prmtop", "inputs/tyk2_tip3p.pdb"),
    "bace": ("inputs/bace.prmtop", "inputs/bace.pdb"),
    "apoa1": ("inputs/apoa1.prmtop", "inputs/apoa1.pdb"),
}
sys.path.insert(0, os.path.join(ROOT, "python"))


def complete_rigid_water(system, topology):
    """Rigid water for topologies without an H-H bond. OpenMM's rigidWater constrains the bonds that a water has in
    the topology; a prmtop written from a flexible-water System has none between the hydrogens, and its water would
    keep a flexible angle. Add the H-H constraint, at the distance fixed by the two O-H constraints and the angle's
    equilibrium value."""
    length = {}
    for k in range(system.getNumConstraints()):
        i, j, d = system.getConstraintParameters(k)
        length[(min(i, j), max(i, j))] = d.value_in_unit(u.nanometer)
    angle = {}
    for f in system.getForces():
        if isinstance(f, mm.HarmonicAngleForce):
            for k in range(f.getNumAngles()):
                i, j, l, theta, _ = f.getAngleParameters(k)
                angle[(j, min(i, l), max(i, l))] = theta.value_in_unit(u.radian)
    for res in topology.residues():
        atoms = list(res.atoms())
        symbols = [a.element.symbol if a.element is not None else "" for a in atoms]
        if sorted(symbols) != ["H", "H", "O"]:
            continue
        o = atoms[symbols.index("O")].index
        h1, h2 = [a.index for a, s in zip(atoms, symbols) if s == "H"]
        r1, r2 = length.get((min(o, h1), max(o, h1))), length.get((min(o, h2), max(o, h2)))
        if r1 is None or r2 is None or (min(h1, h2), max(h1, h2)) in length:
            continue
        theta = angle.get((o, min(h1, h2), max(h1, h2)))
        if theta is None:
            raise ValueError(f"water {res.name} {res.id} has neither an H-H bond nor an H-O-H angle: cannot make it rigid")
        system.addConstraint(h1, h2, math.sqrt(r1 * r1 + r2 * r2 - 2 * r1 * r2 * math.cos(theta)))


def build(top, pdb):
    """The System of a test (settings in the module docstring), its positions and box, from an AMBER prmtop."""
    coords = app.PDBFile(os.path.join(ROOT, pdb))
    box = coords.topology.getPeriodicBoxVectors()
    settings = dict(nonbondedMethod=app.PME, nonbondedCutoff=9.0 * u.angstrom, switchDistance=7.5 * u.angstrom,
                    constraints=app.HBonds, rigidWater=True, flexibleConstraints=True, hydrogenMass=4.032 * u.amu)
    prmtop = app.AmberPrmtopFile(os.path.join(ROOT, top), periodicBoxVectors=box)
    system = prmtop.createSystem(**settings)
    complete_rigid_water(system, prmtop.topology)
    system.setDefaultPeriodicBoxVectors(*box)
    return system, coords.positions, box


def openmm_forces(system, positions, box):
    s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for f in s.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setEwaldErrorTolerance(1e-6)
    c = mm.Context(s, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPeriodicBoxVectors(*box)
    c.setPositions(positions)
    return c.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer) / 41.84


def engine_forces(system, positions, box, work):
    from acemd_engine import Engine, system_arrays, run_settings

    records = system_arrays(system)
    records["positions"] = np.array(positions.value_in_unit(u.angstrom), dtype=np.float64)
    edges = np.array([[float(x) * 10 for x in v.value_in_unit(u.nanometer)] for v in box])
    records["box"] = np.array([edges[0][0], edges[1][1], edges[2][2]])
    records["box_tilt"] = np.array([edges[1][0], edges[2][0], edges[2][1]])
    records["temperature"] = 300.0
    records.update(run_settings({"run": 1, "thermostat": True, "trajectoryperiod": 1,
                                  "fastmode": os.environ.get("ACEMD_TEST_FASTMODE", "0") not in ("", "0")}, {}))
    records["output_dir"] = work
    dump = os.path.join(work, "f.bin")
    os.environ["ACEMD_DUMP_FORCES"], os.environ["ACEMD_DUMP_FORCES_ONLY"] = dump, "1"
    engine = Engine()
    try:
        engine.set(records)
        engine.initialize()
        engine.run()
    finally:
        engine.close()
        del os.environ["ACEMD_DUMP_FORCES"], os.environ["ACEMD_DUMP_FORCES_ONLY"]
    return np.fromfile(dump, np.float32).reshape(-1, 4)[:, :3].astype(float)


def relative_error(system, positions, force, ref):
    x = np.array(positions.value_in_unit(u.nanometer))
    n = system.getNumParticles()
    rows, cols, vals = [], [], []
    for k in range(system.getNumConstraints()):
        i, j, _ = system.getConstraintParameters(k)
        r = x[i] - x[j]
        r /= np.linalg.norm(r)
        for d in range(3):
            rows += [k, k]; cols += [3 * i + d, 3 * j + d]; vals += [r[d], -r[d]]
    D = (force - ref).ravel()
    if system.getNumConstraints():
        G = sp.csr_matrix((vals, (rows, cols)), shape=(system.getNumConstraints(), 3 * n))
        D = D - G.T @ spl.lsqr(G.T, D, atol=1e-12, btol=1e-12, iter_lim=10000)[0]
    return float(np.sqrt((D.reshape(-1, 3) ** 2).sum(1).mean() / (ref ** 2).sum(1).mean()))


def _xml(name, kind):
    return os.path.join(ROOT, "inputs", f"{name}.{kind}.xml.gz")


def write_inputs(name):
    """The System built from the prmtop, and its state: the PDB positions with the constraints applied, velocities
    at 300 K (seeded) and the box. Fixed gzip time stamps: the same OpenMM writes the same bytes."""
    system, positions, box = build(*SYSTEMS[name])
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    ctx.applyConstraints(1e-10)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
    state = ctx.getState(getPositions=True, getVelocities=True)
    for kind, obj in (("system", system), ("state", state)):
        with open(_xml(name, kind), "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(mm.XmlSerializer.serialize(obj).encode())


def load(name):
    """System, positions, box and velocities (OpenMM units) of a test system, from inputs/ (write_inputs)."""
    system, state = (mm.XmlSerializer.deserialize(gzip.open(_xml(name, k), "rt").read()) for k in ("system", "state"))
    return (system, state.getPositions(asNumpy=True), state.getPeriodicBoxVectors(),
            state.getVelocities(asNumpy=True))


def check(names=None):
    results = {}
    for name in names or SYSTEMS:
        system, positions, box, _ = load(name)
        with tempfile.TemporaryDirectory() as work:
            err = relative_error(system, positions, engine_forces(system, positions, box, work),
                                 openmm_forces(system, positions, box))
        results[name] = err
        print(f"{name}: relative RMS force error {err:.2e} (tolerance {TOLERANCE:.0e})", flush=True)
    return results


def test_force_accuracy():
    bad = {k: v for k, v in check().items() if not v <= TOLERANCE}
    assert not bad, f"force error above {TOLERANCE}: {bad}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*")
    ap.add_argument("--write-inputs", action="store_true")
    a = ap.parse_args()
    if a.write_inputs:
        for name in a.systems or SYSTEMS:
            write_inputs(name)
        sys.exit(0)
    res = check(a.systems or None)
    sys.exit(0 if all(v <= TOLERANCE for v in res.values()) else 1)
