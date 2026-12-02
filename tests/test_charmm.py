"""CHARMM36 forces, energy terms, NBFIX and dynamics against OpenMM CUDA."""
import argparse
from functools import lru_cache
import json
import logging
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import openmm as mm
from openmm import app, unit as u

from test_force_accuracy import relative_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
with patch.object(sys, "argv", sys.argv[:1]):
    import check as protocol

CASES = {"dhfr_c36_9": (62.23, 9.0, 7.5), "dhfr_c36_12": (62.23, 12.0, 10.0),
         "dhfr_c36_large": (80.4, 9.0, 7.5)}
AMINO_ACIDS = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
ENERGY = u.kilocalorie_per_mole


@lru_cache(maxsize=2)
def solvated_protein(width):
    pdb = app.PDBFile(str(ROOT / "inputs/dhfr.pdb"))
    mol = app.Modeller(pdb.topology, pdb.positions)
    mol.delete(r for r in mol.topology.residues() if r.name not in AMINO_ACIDS)
    field = app.ForceField("charmm36.xml", "charmm36/water.xml")
    state = random.getstate()
    try:
        random.seed(310045)
        mol.addHydrogens(field, pH=7.0, platform=mm.Platform.getPlatformByName("CPU"))
        mol.addSolvent(field, boxSize=mm.Vec3(width, width, width) * u.angstrom, ionicStrength=.15 * u.molar)
    finally:
        random.setstate(state)
    return field, mol


def fixture(name, hmr=True, folder=None):
    if folder:
        folder = folder / name
        system = mm.XmlSerializer.deserialize((folder / ("system.xml" if hmr else "standard-mass.xml")).read_text())
        positions = np.load(folder / "equilibrated.npy") * u.angstrom
        bonds = {tuple(sorted(pair)) for pair in np.load(folder / "bonds.npy")}
    else:
        width, cutoff, switch = CASES[name]
        field, mol = solvated_protein(width)
        system = field.createSystem(mol.topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.angstrom,
                                    switchDistance=switch * u.angstrom, constraints=app.HBonds, rigidWater=True,
                                    flexibleConstraints=True, hydrogenMass=4.032 * u.amu if hmr else None)
        positions = mol.positions
        bonds = {tuple(sorted((a.index, b.index))) for a, b in mol.topology.bonds()}
    return system, positions, system.getDefaultPeriodicBoxVectors(), bonds


def equilibrate(system, positions, md_steps):
    integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtosecond)
    integrator.setRandomNumberSeed(310045)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    context.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=500)
    context.setVelocitiesToTemperature(300 * u.kelvin, 310045)
    integrator.step(md_steps)
    return context.getState(getPositions=True).getPositions(asNumpy=True)


def reference_groups(system, bonds):
    """Split Urey-Bradley in the reference by physical topology bonds."""
    ref = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for index, force in enumerate(ref.getForces()):
        if not isinstance(force, mm.HarmonicBondForce):
            continue
        physical, urey = mm.HarmonicBondForce(), mm.HarmonicBondForce()
        urey.setName("Urey-Bradley")
        for i in range(force.getNumBonds()):
            a, b, d, k = force.getBondParameters(i)
            f = physical if tuple(sorted((a, b))) in bonds else urey
            f.addBond(a, b, d, k)
        ref.removeForce(index)
        ref.addForce(physical)
        ref.addForce(urey)
        break
    return ref


def term_energies(system, context):
    names = {mm.HarmonicBondForce: "Bond", mm.HarmonicAngleForce: "Angle", mm.PeriodicTorsionForce: "Dihedral",
             mm.CustomTorsionForce: "Improper", mm.CMAPTorsionForce: "CMAP", mm.NonbondedForce: "Non-bonded",
             mm.CustomNonbondedForce: "Non-bonded", mm.CustomBondForce: "Non-bonded"}
    energies = {}
    for i, f in enumerate(system.getForces()):
        name = "Urey-Bradley" if f.getName() == "Urey-Bradley" else names.get(type(f))
        if name:
            e = context.getState(getEnergy=True, groups={i}).getPotentialEnergy().value_in_unit(ENERGY)
            energies[name] = energies.get(name, 0.0) + e
    energies["Potential"] = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(ENERGY)
    return energies


def run_case(name, data, normal, work, full):
    system, positions, box, bonds = data
    ref_system, c_ref = protocol.openmm_context(reference_groups(system, bonds), "double", tol=1e-6)
    c_ref.setPositions(positions)
    c_ref.applyConstraints(1e-10)
    xq = c_ref.getState(getPositions=True).getPositions(asNumpy=True)
    x = xq.value_in_unit(u.angstrom)
    energies = term_energies(ref_system, c_ref)
    f_ref = protocol.forces_at(c_ref, [x])[0]
    _, c_def = protocol.openmm_context(system, "single")
    f_def = protocol.forces_at(c_def, [x])[0]
    checks, terms = [], {}

    def record(label, value, limit):
        good = bool(abs(value) <= limit)
        checks.append(dict(check=label, value=float(value), limit=float(limit), ok=good))
        print(f"  {'PASS' if good else 'FAIL'} {label:27} {value:12.6g}  limit {limit:.6g}", flush=True)

    print(f"{name} with {len(x)} atoms", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    force_dump = work / "force.bin"
    with patch.dict("os.environ", {"ACEMD_DUMP_FORCES": str(force_dump), "ACEMD_SEED":"310045"}):
        _, messages = protocol.engine_run(system, x, box, str(work / "step0"),
                                         {"run": 0, "stepzero": True, "trajectoryperiod": 1})
    row = protocol.read_csv(work / "step0")[0]
    if name == "dhfr_c36_9":
        assert any("Coulomb: BCC" in line for line in messages)
    if name == "dhfr_c36_12":
        assert any("PME (ESP)" in line and "prolate" in line for line in messages)
    for key in ("Bond", "Angle", "Urey-Bradley", "Dihedral", "Improper", "CMAP", "Non-bonded", "Potential"):
        terms[key] = dict(engine=row[key], openmm=energies[key], difference=row[key]-energies[key])
        print(f"  {key:14} ACEMD {row[key]:13.6f}  OpenMM {energies[key]:13.6f}  delta {row[key]-energies[key]:+.6f}",
              flush=True)
    for line in messages:
        if any(s in line for s in ("LJ types", "BCC selection", "Coulomb:", "Nonbonded (NT", "ESP PME", "WARNING")):
            print(line, flush=True)
    record("relative potential energy", (row["Potential"]-energies["Potential"])/abs(energies["Potential"]), 1e-3)
    record("largest bonded term delta", max(abs(terms[key]["difference"]) for key in
           ("Bond", "Angle", "Urey-Bradley", "Dihedral", "Improper", "CMAP")), .05)
    force = np.fromfile(force_dump, np.float32).reshape(-1,4)[:,:3].astype(float)
    record("relative step zero force", relative_error(system, xq, force, f_ref), relative_error(system, xq, f_def, f_ref))

    if full:
        with patch.dict("os.environ", {"ACEMD_SEED":"310045"}):
            state, _ = protocol.engine_run(system, x, box, str(work / "nvt"),
                {"run": 100000, "timestep": 4., "thermostat": True, "trajectoryperiod": 500})
            t = [r["Temperature (K)"] for r in protocol.read_csv(work / "nvt")]
            record("NVT temperature delta", float(np.mean(t[len(t)//5:])) - 300., 1.)
            pos, vel = state[:2]
            protocol.engine_run(system, pos, box, str(work / "applied"), {
                "run":16, "timestep":4., "thermostat":False, "trajectoryperiod":1,
                "stepzero":True, "trajectoryfile":"applied.dcd"}, velocities=vel)
            L = np.asarray([float(box[i][i].value_in_unit(u.angstrom)) for i in range(3)])
            f = protocol.read_dcd(work/"applied/applied.dcd")[-(protocol.WINDOW+1):]
            f = pos + (f-pos) - L*np.round((f-pos)/L)
            integ = mm.VerletIntegrator(.004)
            integ.setConstraintTolerance(1e-6)
            _, ctx = protocol.openmm_context(system, "mixed", integrator=integ)
            ctx.setPositions(pos*.1)
            ctx.setVelocities(vel/protocol.AKMA)
            trajectory = [pos]
            for _ in range(16):
                integ.step(1)
                trajectory.append(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom))
            trajectory = np.asarray(trajectory[-(protocol.WINDOW+1):])
            mass = np.asarray([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(len(x))])
            groups = protocol.constraint_groups(system)
            a, b = [protocol.applied_error(frames, protocol.forces_at(c_ref, frames[1:-1]), mass, groups, L, 4.)
                    for frames in (f, trajectory)]
            record("relative applied force", a, b)
            del ctx, c_def, c_ref
            standard, _, _, _ = normal
            state2, _ = protocol.engine_run(standard, pos, box, str(work / "nvt2"),
                {"run":20000, "timestep":2., "thermostat":True, "trajectoryperiod":500})
            for dt, sysm, start, v in ((4,system,pos,vel), (2,standard,*state2[:2])):
                out = work/f"nve{dt}"
                protocol.engine_run(sysm, start, box, str(out), {"run":500000, "timestep":dt,
                                    "thermostat":False, "trajectoryperiod":2000}, velocities=v)
                drift, fluct = protocol.drift(protocol.read_csv(out), len(x), dt)
                record(f"{dt} fs NVE drift", drift, .02)
                record(f"{dt} fs NVE fluctuation", fluct, .002)
    return dict(case=name, atoms=len(x), checks=checks, terms=terms)


def test_nbfix():
    top = app.Topology()
    chain = top.addChain()
    for name, element in (("SOD", app.element.sodium), ("CLA", app.element.chlorine)):
        top.addAtom(name, element, top.addResidue(name, chain))
    field = app.ForceField("charmm36.xml", "charmm36/water.xml")
    system = field.createSystem(top, nonbondedMethod=app.NoCutoff)
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            for i in range(2):
                _, sigma, epsilon = f.getParticleParameters(i)
                f.setParticleParameters(i, 0, sigma, epsilon)
    x = np.asarray([[0.,0.,0.], [3.3,0.,0.]])
    _, context = protocol.openmm_context(system, "double", tol=1e-6)
    context.setPositions(x*.1)
    reference = context.getState(getForces=True, getEnergy=True)
    expected_force = reference.getForces(asNumpy=True).value_in_unit(ENERGY/u.angstrom)
    expected_energy = reference.getPotentialEnergy().value_in_unit(ENERGY)
    lj = next(f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce))
    tables = {lj.getTabulatedFunctionName(i): lj.getTabulatedFunction(i).getFunctionParameters()
              for i in range(lj.getNumTabulatedFunctions())}
    nt = tables["acoef"][0]
    types = [int(lj.getParticleParameters(i)[0]) for i in range(2)]
    diagonal = [i*(nt+1) for i in types]
    A = np.asarray(tables["acoef"][2])[diagonal]
    B = np.asarray(tables["bcoef"][2])[diagonal]
    sigma = np.mean((A/B)**(1/6))
    epsilon = np.sqrt(np.prod(B*B/(4*A)))
    mixed_energy = (4*epsilon*((sigma/.33)**12 - (sigma/.33)**6) * u.kilojoule_per_mole).value_in_unit(ENERGY)
    assert abs(expected_energy-mixed_energy) > .01
    with tempfile.TemporaryDirectory() as work:
        force_dump = Path(work)/"force.bin"
        with patch.dict("os.environ", {"ACEMD_DUMP_FORCES": str(force_dump)}):
            protocol.engine_run(system, x, system.getDefaultPeriodicBoxVectors(), work,
                                {"run":0, "stepzero":True, "trajectoryperiod":1})
        force = np.fromfile(force_dump, np.float32).reshape(-1,4)[:,:3]
        energy = protocol.read_csv(work)[0]["Non-bonded"]
    assert abs(expected_energy) > 0.01
    assert np.allclose(force, expected_force, rtol=1e-5, atol=1e-6)
    assert abs(energy-expected_energy) <= .005001
    print(f"NBFIX sodium chloride pair force {force[0,0]:.6g} kcal/mol/A and energy {energy:.2f} kcal/mol")


def test_charmm():
    test_nbfix()
    with tempfile.TemporaryDirectory() as work:
        for name in ("dhfr_c36_9", "dhfr_c36_12"):
            system, x, box, bonds = fixture(name)
            x = equilibrate(system, x, 0)
            row = run_case(name, (system,x,box,bonds), None, Path(work)/name, False)
            assert all(x["ok"] for x in row["checks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--step-zero", action="store_true")
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    args = parser.parse_args()
    available = CASES if args.fixtures is None else {p.parent.name for p in args.fixtures.glob("*/system.xml")}
    if any(name not in available for name in args.cases):
        parser.error(f"choose CHARMM36 fixtures from {', '.join(sorted(available))}")
    logging.getLogger("acemd").setLevel(logging.INFO)
    test_nbfix()
    results = []
    with tempfile.TemporaryDirectory() as work:
        for name in args.cases:
            system, x, box, bonds = fixture(name, folder=args.fixtures)
            if args.fixtures is None:
                x = equilibrate(system, x, 20000)
            normal = fixture(name, hmr=False, folder=args.fixtures) if not args.step_zero else None
            results.append(run_case(name, (system,x,box,bonds), normal, Path(work)/name, not args.step_zero))
            if args.report:
                args.report.write_text(json.dumps(results,indent=2)+"\n")
    return int(any(not x["ok"] for r in results for x in r["checks"]))


if __name__ == "__main__":
    sys.exit(main())
