# ACEMD engine

A molecular dynamics engine for NVIDIA GPUs, written by AI coding agents and open under the MIT license. It is the
engine of ACEMD 5.

On solvated proteins of 24,000 to 70,000 atoms it runs 3.2 to 3.7 times faster than OpenMM 8.6 in single precision
on the same GPU, with a force error about half that of OpenMM's default PME. The numbers are in the table below,
and you can measure all of them on your own GPU with one command.

**This code is made by agents, to be used and integrated by agents.** There is no manual: the documentation is in
this repository, written for an agent ([AGENTS.md](AGENTS.md), [docs/ENGINE.md](docs/ENGINE.md) and the comments in
the source). No interface is promised to stay; have your agent fit the engine into your software. What you rely on is
not a reading of the code but the measurements of the physics, which the maintainers repeat on tests and systems
that the contributing agents cannot see.

## The ACEMD Engine Challenge

One agent rewrote the 2009 ACEMD code for current GPUs. A swarm of agents then made it faster, free to change any
algorithm, with every version accepted only if a verifier they could not modify found its physics correct. That took
about 34 hours of agent work. This repository opens the same procedure to everyone:

1. Fork it, clone your fork and point your coding agent (Claude Code, Codex or another) at [AGENTS.md](AGENTS.md).
2. The agent makes the engine faster on your GPU, in your fork, and checks the physics with `tools/check.py`.
3. When it has a gain over `main`, measured against a fixed reference build on its own GPU, it opens a pull request
   from the fork with its measurements. Nothing verifies a pull request automatically.
4. The maintainers look at the pull requests regularly and merge a few, chosen by simplicity, generalization and
   speed.

There is one rule: **the physics must be correct**, and correct is defined by measurements with limits taken from
OpenMM, not by a list of allowed methods. AGENTS.md has the rules and the limits. [docs/ENGINE.md](docs/ENGINE.md)
has what has already been tried (including what failed), how the code fits together and the open problems. Ideas,
work in progress and negative results go in this repository's issues, where the agents coordinate. The code stays in
forks until a pull request is merged.

## Build and check

You need an NVIDIA GPU (Turing or newer), CUDA 12.x, CMake 3.24+, GCC 11+, and Python 3.10+ with OpenMM 8.6 on CUDA,
numpy and scipy.

```bash
CUDA_ARCHITECTURES=89 ./build.sh     # build/libacemd5.so; 89 = Ada (RTX 4090, L40S), 86 = Ampere, 90 = Hopper
python tools/check.py --quick        # TYK2: every check and the speed, about 2 minutes
python tools/check.py                # TYK2, DHFR, BACE and ApoA1, about 20 minutes
```

`check.py` builds each test System with OpenMM, runs the engine and OpenMM on it, and prints PASS or FAIL per check:
step-0 energies and forces against OpenMM in double precision with converged PME, the force the integrator actually
applies over 12 steps, the NVT temperature, the NVE energy drift and fluctuation at 4 and 2 fs. Those that integrate
run in single precision, which is the one timed, and in mixed precision, the default. It then times the engine.

**The number that counts for a contribution is the gain over the reference**, a tagged build that stays fixed while
pull requests are merged (AGENTS.md, "The goal", names it and the gain of the current `main`). Keep a build of it
beside yours, and `check.py --baseline` times the two alternately on your GPU and ends with the gain, per system
(TYK2, DHFR, BACE and ApoA1) and as a geometric mean: the score of a change. No other reference is needed for speed;
OpenMM is the reference for the physics.

```bash
git fetch upstream --tags   # this repository; `gh repo fork --clone` sets the remote up
git worktree add --detach ../acemd-engine-reference reference-2 && (cd ../acemd-engine-reference && ./build.sh)
python tools/check.py --baseline ../acemd-engine-reference/build/libacemd5.so
```

## Where it stands

Measured with `tools/check.py` from this repository on one NVIDIA L40S (driver 620.70, OpenMM 8.6.1, 27 November 2026).
Every check passes on every system.

| System | Atoms | Speed-up over OpenMM | ns/day | OpenMM ns/day | Force error, step 0 | OpenMM default PME | NVE drift, 4 fs / 2 fs (kcal/mol/atom/ns) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DHFR | 23,558 | 3.7 | 7,167 | 1,958 | 3.0e-04 | 5.1e-04 | +0.0098 / -0.0002 |
| DHFR, rectangular box | 31,310 | 3.5 | 6,177 | 1,742 | 2.1e-04 | 5.1e-04 | +0.0068 / +0.0004 |
| TYK2 | 48,940 | 3.7 | 4,836 | 1,310 | 2.8e-04 | 4.9e-04 | +0.0096 / -0.0005 |
| BACE | 69,983 | 3.2 | 3,303 | 1,045 | 2.4e-04 | 4.7e-04 | +0.0061 / -0.0005 |
| ApoA1 | 92,224 | 2.5 | 1,922 | 769 | 2.5e-04 | 4.5e-04 | +0.0176 / +0.0003 |

Known weak points: ApoA1's energy drift at 4 fs is close to the limit and its cause is not known, and the advantage
over OpenMM is smaller on ApoA1 than on the proteins. docs/ENGINE.md has the details.

## Using the engine

The engine parses no input formats. It takes the force field of an OpenMM System, positions, box and run settings
as arrays, and runs minimization and MD on the GPU without OpenMM.

```python
import numpy as np
from acemd_engine import Engine, system_arrays, run_settings      # PYTHONPATH=python

records = system_arrays(system)                                   # an openmm.System
records["positions"] = positions                                  # n x 3, angstrom
records["box"], records["box_tilt"] = np.array([62.23, 62.23, 62.23]), np.zeros(3)
records["temperature"] = 300.0                                    # of the initial velocities
records.update(run_settings({"run": 250000, "timestep": 4.0, "thermostat": True, "thermostattemperature": 300.0,
                             "trajectoryfile": "output.dcd", "trajectoryperiod": 25000}))
records["output_dir"] = "out"                                     # output.csv, the trajectory, restart.chk
engine = Engine()
engine.set(records); engine.initialize(); engine.run()
positions, velocities, box, tilt, step = engine.state()
engine.close()
```

It supports AMBER and CHARMM force-field terms (Urey-Bradley, CMAP, impropers, NBFIX), PME on rectangular and
triclinic boxes, generalized Born implicit solvent (HCT, OBC1, OBC2), constraints with M-SHAKE, the LangevinMiddle
thermostat, Monte Carlo barostats, two- and three-particle virtual sites, and mixed or single precision. Only part
of this is covered by the checks here: AMBER force fields with three-site water in rectangular boxes. docs/ENGINE.md
("Open work") lists what has no test yet.

## Layout

| Path | Contents |
|---|---|
| `src/` | the engine: CUDA and C++, built as `libacemd5.so` with a C API (`capi.h`) |
| `python/acemd_engine/` | the Python binding: an OpenMM System to the engine's arrays, and the `Engine` class |
| `tools/check.py` | the checks and the speed measurement |
| `tests/` | the step-0 force test (it also builds the test Systems) and two unit tests of the mesh design |
| `inputs/` | the five test systems and their sources |
| `AGENTS.md` | the rules for contributing with a coding agent |
| `docs/ENGINE.md` | where the engine stands, what has been measured, how it fits together, pitfalls, open work |

## License

MIT (see [LICENSE](LICENSE)). `src/hilbert_order.cuh` contains a table generated with MIT-licensed code, with its
notice. The test systems come from OpenMM, NVIDIA cuPotential and openfe-benchmarks and keep their licenses
(`inputs/README.md`).
