"""Step-0 potential energy against the step-0 forces, with the default settings and with fastmode.

Each atom is moved along its own step-0 force F_i (ACEMD_DUMP_FORCES): d_i = F_i / |F_i|, with P removing the
components of d along the constraints, to x + k h Pd for k = -2, -1, 1, 2, h such that the largest move is MAX_MOVE.
The four-point central difference of the potential energy (output.csv at step 0, printed to 0.01 kcal/mol),
2 h dE = (8 (E1 - E-1) - (E2 - E-2)) / 6, whose error is of fifth order in h, must then equal the work of the forces,
-2 h F.Pd, within TOLERANCE. The limit is in kcal/mol, not relative to the work (80 to 4000 kcal/mol on these
systems), so that a system with small forces is held to the same accuracy as the others.
This checks every energy kernel against its force kernel, including the LJ forms that the dynamics checks see only
through the conserved energy: fastmode's compact switch and shared ramp, and the switch of the defaults.
Systems and settings as tests/test_force_accuracy.py; everything runs through the engine library, no OpenMM context.

usage: python tests/test_energy_consistency.py [systems]   (needs a GPU, build/libacemd5.so or $ACEMD_LIBRARY, scipy)
"""
import argparse
import csv
import os
import sys
import tempfile

import numpy as np
import openmm.unit as u
import scipy.sparse as sp
import scipy.sparse.linalg as spl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_force_accuracy as tfa  # noqa: E402

TOLERANCE = 0.15  # kcal/mol
MAX_MOVE = 1e-2  # A


def forces(system, positions, box, work, fastmode):
    os.environ["ACEMD_TEST_FASTMODE"] = "1" if fastmode else "0"
    try:
        return tfa.engine_forces(system, positions, box, work)
    finally:
        del os.environ["ACEMD_TEST_FASTMODE"]


def energy(system, x, box, work, fastmode):
    """output.csv's step-0 potential energy (kcal/mol) at positions x (A)."""
    from acemd_engine import Engine, system_arrays, run_settings

    records = system_arrays(system)
    records["positions"] = np.asarray(x, dtype=np.float64)
    edges = np.array([[float(c) * 10 for c in v.value_in_unit(u.nanometer)] for v in box])
    records["box"] = np.array([edges[0][0], edges[1][1], edges[2][2]])
    records["box_tilt"] = np.array([edges[1][0], edges[2][0], edges[2][1]])
    records["temperature"] = 300.0
    records.update(run_settings({"run": 0, "stepzero": True, "thermostat": False, "fastmode": fastmode}, {}))
    os.makedirs(work, exist_ok=True)
    records["output_dir"] = work
    engine = Engine()
    try:
        engine.set(records)
        engine.initialize()
        engine.run()
    finally:
        engine.close()
    with open(os.path.join(work, "output.csv")) as f:
        return float(next(csv.DictReader(f))["Potential"])


def project(system, x, f):
    """f without its components along the constraints at positions x."""
    rows, cols, vals = [], [], []
    for k in range(system.getNumConstraints()):
        i, j, _ = system.getConstraintParameters(k)
        r = (x[i] - x[j]) / np.linalg.norm(x[i] - x[j])
        for d in range(3):
            rows += [k, k]; cols += [3 * i + d, 3 * j + d]; vals += [r[d], -r[d]]
    v = f.ravel()
    if system.getNumConstraints():
        G = sp.csr_matrix((vals, (rows, cols)), shape=(system.getNumConstraints(), v.size))
        v = v - G.T @ spl.lsqr(G.T, v, atol=1e-12, btol=1e-12, iter_lim=10000)[0]
    return v.reshape(-1, 3)


def check(names=None):
    results = {}
    for name in names or tfa.SYSTEMS:
        system, positions, box = tfa.build(*tfa.SYSTEMS[name])
        x = np.array(positions.value_in_unit(u.angstrom))
        for fastmode in (False, True):
            with tempfile.TemporaryDirectory() as work:
                f = forces(system, positions, box, work, fastmode)
                d = project(system, x, f / np.linalg.norm(f, axis=1, keepdims=True))
                h = MAX_MOVE / np.sqrt((d ** 2).sum(1)).max()
                work_done = 2 * h * float((f * d).sum())
                e = {k: energy(system, x + k * h * d, box, os.path.join(work, str(k)), fastmode) for k in (-2, -1, 1, 2)}
                de = (8 * (e[1] - e[-1]) - (e[2] - e[-2])) / 6  # 2 h times the derivative
            err = abs(de + work_done)
            key = f"{name}{' fastmode' if fastmode else ''}"
            results[key] = err
            print(f"{key}: energy change {de:.2f} kcal/mol, work of the forces {-work_done:.2f}, difference {err:.2f} "
                  f"(tolerance {TOLERANCE})", flush=True)
    return results


def test_energy_consistency():
    bad = {k: v for k, v in check().items() if not v <= TOLERANCE}
    assert not bad, f"energy and forces disagree by more than {TOLERANCE}: {bad}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*")
    a = ap.parse_args()
    res = check(a.systems or None)
    sys.exit(0 if all(v <= TOLERANCE for v in res.values()) else 1)
