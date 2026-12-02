"""Validate fastmode and non-default periodic cutoffs with the public physics protocol."""
import argparse
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
with patch.object(sys, "argv", sys.argv[:1]):
    import check as protocol

import numpy as np
import openmm as mm
from openmm import app, unit as u


@dataclass(frozen=True)
class Case:
    system: str
    cutoff: float = 9.0
    switch: float | None = 7.5
    fastmode: bool = False
    compact_only: bool = False


CASES = {
    **{f"fast_{name}": Case(name, fastmode=True)
       for name in ("dhfr", "dhfr_ortho", "tyk2", "bace", "apoa1")},
    "compact_dhfr": Case("dhfr", fastmode=True, compact_only=True),
    "fast_water": Case("water", fastmode=True),
    "switch8": Case("dhfr", 8.0, 6.5),
    "switch10": Case("dhfr", 10.0, 8.5),
    "switch12": Case("dhfr", 12.0, 10.0),
    "unswitched10": Case("dhfr", 10.0, None),
    "unswitched12": Case("dhfr", 12.0, None),
}


def long_water_box():
    field = app.ForceField("amber14/tip3p.xml")
    model = app.Modeller(app.Topology(), [])
    model.addSolvent(field, model="tip3p", boxSize=mm.Vec3(12.0, 5.0, 4.5) * u.nanometer)
    system = field.createSystem(model.topology, nonbondedMethod=app.PME, nonbondedCutoff=.9 * u.nanometer,
                                constraints=app.HBonds, rigidWater=True, flexibleConstraints=True)
    integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtosecond)
    integrator.setRandomNumberSeed(340051)
    _, context = protocol.openmm_context(system, "mixed", integrator=integrator)
    context.setPositions(model.positions)
    mm.LocalEnergyMinimizer.minimize(context, maxIterations=500)
    context.setVelocitiesToTemperature(300 * u.kelvin, 340051)
    integrator.step(10000)
    positions = context.getState(getPositions=True).getPositions(asNumpy=True)
    return system, positions, system.getDefaultPeriodicBoxVectors()


def build_case(case):
    if case.system == "water":
        system, positions, box = long_water_box()
    else:
        system, positions, box = protocol.build(case.system)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    nb.setCutoffDistance(case.cutoff * u.angstrom)
    nb.setUseSwitchingFunction(case.switch is not None)
    if case.switch is not None:
        nb.setSwitchingDistance(case.switch * u.angstrom)
    return system, positions, box


def check_case(name, quick=False):
    logging.getLogger("acemd").setLevel(logging.INFO)
    case = CASES[name]
    data = build_case(case)
    original_run = protocol.engine_run
    observed = []

    def engine_run(system, x, box, work, settings, *args, **kwargs):
        result = original_run(system, x, box, work, {**settings, "fastmode": case.fastmode}, *args, **kwargs)
        if not observed:
            observed.extend(line for line in result[1] if any(label in line for label in (
                "Coulomb:", "BCC selection:", "Prolate mesh", "PME (ESP)", "ordinary LJ", "# Cutoff", "Final travel plan",
                "overflow", "WARNING")))
            print("\n".join(observed), flush=True)
        return result

    def engine_forces(system, positions, box, work):
        dump = Path(work) / "force.bin"
        with patch.dict(os.environ, {"ACEMD_DUMP_FORCES": str(dump)}):
            engine_run(system, positions.value_in_unit(u.angstrom), box, work,
                       {"run": 0, "stepzero": True, "thermostat": False, "trajectoryperiod": 1})
        return np.fromfile(dump, np.float32).reshape(-1, 4)[:, :3].astype(float)

    env = {"ACEMD_SEED": "340051"}
    if case.compact_only:
        env["ACEMD_NO_SHARED_LJ"] = "1"
    with patch.dict(os.environ, env), patch.object(protocol, "build", return_value=data), \
         patch.object(protocol, "engine_run", engine_run), patch.object(protocol.tfa, "engine_forces", engine_forces):
        row = protocol.check(name, quick=quick, baseline=None, speed=False)
    expected = ["# Coulomb: BCC" if case.system != "water" and case.cutoff <= 9 else "# PME (ESP)"]
    if case.system == "water":
        expected.append("# Prolate mesh for the LJ ramp: Coulomb direct space 7.50 A")
    if case.fastmode:
        compact = case.compact_only or any("outside the force-budget model" in line for line in observed)
        expected.append("# Moment-preserving ordinary LJ switch" if compact else "# Shared conservative ordinary LJ ramp")
    for label in expected:
        if not any(line.startswith(label) for line in observed):
            raise AssertionError(f"{name} did not exercise the requested path: {label}")
    row["path"] = observed
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--quick", action="store_true", help="use the public protocol's shorter trajectories")
    args = parser.parse_args()
    rows = []
    for name in args.cases:
        rows.append(check_case(name, args.quick))
        if args.out:
            args.out.write_text(json.dumps(rows, indent=2) + "\n")
    return int(any(not item["ok"] for row in rows for item in row["checks"]))


if __name__ == "__main__":
    sys.exit(main())
