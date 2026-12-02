# The engine: what to know before changing it

Where the engine stands, what has already been measured, how the code fits together, the pitfalls already found and
the open work. The rules for contributing are in [AGENTS.md](../AGENTS.md); the build and the checks are in
[README.md](../README.md). Paths are relative to the repository root.

## Where the engine stands (26 November 2026, NVIDIA L40S)

3.2 to 3.7 times OpenMM 8.6.1 single precision on DHFR, TYK2 and BACE (24,000 to 70,000 atoms); step-0 force error
2.1e-4 to 3.0e-4; README.md has the table. On ApoA1 (92,224 atoms, 108.9 A box, `--systems apoa1`): 2.5 times OpenMM,
force error 2.5e-4. Known differences from a clean run of the tests:

- ApoA1's NVE drift at 4 fs is +0.018 kcal/mol/atom/ns, nine tenths of the limit (the proteins: +0.006 to +0.010). It
  is the same with the prolate mesh, B-spline PME and three two-mesh radii, so it is not the long-range method; at
  2 fs it is +0.0003.
  The cause is not known (ApoA1 is the only system with lipids).
- The default LJ switching function is CHARMM's, not OpenMM's: step-0 energies differ from OpenMM by about 6e-5
  (relative), inside the limit. `ACEMD_OPENMM_SWITCH=1` gives OpenMM's and costs 1-4 % in speed.

## What has been measured already

Each of these cost GPU hours. Repeat one only with a new idea of why the outcome would differ.

- **Long-range method.** In this engine, at equal force accuracy, the two-mesh (BCC) scheme is 1.3 times faster than
  Ewald summation with prolates and than the u-series on a regular mesh, and 1.9 times faster than the Gaussian split
  with B-splines. Its speed is flat in accuracy: from a force error of 1e-3 to 7e-5 costs 15 %. The regular-mesh
  path here has had little tuning.
- **Long-range settings on ApoA1** (108.9 A, outside the two-mesh force-budget model). 16 settings timed in one
  session: two meshes at fixed radii 6.5-8.7 A, the budget model extended to 3.4 A spacing (`ACEMD_BCC_HMAX`,
  `ACEMD_BCC_MINRATIO`), the prolate mesh at 6-9 A with the grid refined in proportion (`ACEMD_ELECTRO_CUTOFF`,
  `ACEMD_ESP_GRIDSPACING`). Everything with a force error below 3e-4 is within 10 % in speed. Best: prolate 6.5 A on
  64^3 (1,901 ns/day), then two meshes at 7.62 A (1,863, now the fallback, ratio 0.070), then the old 8.66 A (1,795).
  ApoA1's lower speed relative to OpenMM (2.5 times, against 3.2 to 3.7 on the proteins) is therefore not in the mesh.
- **Multiple time stepping.** Outer Lennard-Jones forces every third step: +2 to +5 %, twice the energy drift.
  Direct-space Coulomb and LJ shells every third step: passes the checks, slower once combined with the current pair
  lists. Cycles of 4 or 6, and mesh forces every second step: fail energy conservation.
- **Water constraints.** Single-precision SETTLE instead of M-SHAKE: no speed, and it loses about 0.02 kcal/mol/atom/ns.
- **Pair lists.** Per-atom travel budgets: 2-4 % slower. Adaptive skin: no gain. Grouping waters into tiles: slower.
- **Run loop.** More CUDA graph launches in flight (`ACEMD_GRAPH_DEPTH`) or larger batches: no change.
- **LJ switching function.** OpenMM's quintic instead of CHARMM's: 1-4 % slower, same force error and drift.

Where time is known to remain:

- The thermostatted step: LangevinMiddle costs 3-4 % more than the velocity-Verlet Langevin integrator it replaced.
- Systems away from 50,000 atoms: the throughput per atom is highest on TYK2 and lower on DHFR and BACE.
- Systems with less water. ApoA1 is 70 % water by atoms (the proteins 90 %): 53 % of its atoms carry LJ, against
  40 %, and the engine's Coulomb-only rows for water hydrogens save less. A guess, not measured: the advantage over
  OpenMM is smaller there and the long-range part does not explain it.
- Boxes longer than 93 A. The two meshes stay at 32^3 points each, so the Coulomb cutoff grows with the box (7.62 A on
  ApoA1, 5.94 A on TYK2). Larger two-mesh grids for larger boxes have not been tried.
- Boxes the two-mesh scheme does not cover at all (longer than 113 A, elongated, triclinic, cutoffs above 9 A) use
  the prolate mesh or B-spline PME: STMV, Cellulose, membrane systems. The prolate mesh has had little tuning.

## Build and test

```bash
./build.sh                                            # build/libacemd5.so (CUDA_ARCHITECTURES=89 default, JOBS=8)
cmake --build build --parallel 8                      # incremental rebuild
python tools/check.py --quick                         # every check on TYK2, about 4 minutes
python tools/check.py --systems apoa1,dhfr_ortho      # any of dhfr, dhfr_ortho, tyk2, bace, apoa1
python tests/test_force_accuracy.py                   # step-0 force error only, all five systems
c++ -std=c++17 -O3 -Isrc tests/test_bcc_ortho.cpp src/{prolate,bcc_ortho}.cpp -o /tmp/t && /tmp/t   # mesh design, no GPU
```

## How it fits together

- **The engine parses no input formats.** `python/acemd_engine` converts an OpenMM System, positions, box, velocities
  and the run settings to numpy arrays and hands them in memory to the engine library (`build/libacemd5.so`, plain C
  API in `src/capi.h`, loaded with ctypes; no files, no subprocess). `tools/check.py` (`engine_run`) is the complete
  example. Do not add parsers of input formats to the engine; add arrays to `python/acemd_engine/__init__.py` and
  `src/engine_input.cpp` instead.
- The engine (`capi.cpp` -> `build_engine_input` -> `Simulation`) runs inside the Python process. Its log goes
  through `log_printf` (`src/log.hpp`) to a ctypes callback into the `acemd` logger: use `log_printf`, never
  `printf`/stdout. Errors (`fail()`, CUDA errors) are exceptions caught at the C API and raised in Python as
  `RuntimeError`; never `exit()`. One process runs many simulations: no state may carry over between simulations
  (`static` variables, `__constant__`/device pointers set only conditionally). The final state is read back with
  `acemd5_get_state`. C++ writes only outputs (output.csv, restart.chk, .coor/.vel/.xsc, XTC/DCD in `io.cpp`).
  `Simulation::run()`: CUDA graphs of whole steps (batches of 16 with the BCC mesh), force pieces on several streams,
  summed in the kick.
- Meshes: BCC two-coset Ewald (`pme.cu`; near split and influence fitted per box and per the topology's rigid
  water at setup by `bcc_ortho.cpp`; automatic for cutoffs up to 9 A, Coulomb cutoff from 2.42 x the coarsest spacing
  up to a model force budget in water-rich boxes with grid spacing 1.75-2.9 A, else 0.070 x the longest edge for
  edges up to 113 A; LJ-PME's dispersion on the same mesh by `bcc_design.cpp`), prolate ESP (`pme.cu` +
  `prolate.cpp`), B-spline PME (`disp_pme.cu`, also for triclinic and small boxes). Nonbonded: NT cell lists with
  fused list rebuilds, LJ-role travel classes, Coulomb-only rows and a triangular LJ table (`nonbonded.cu`),
  all-pairs kernel for small, triclinic and non-periodic systems.
- Precision: positions are float (+ float low words in mixed precision), forces float, energies double.
- The defaults: force-budget BCC cutoff with the composed near split, CHARMM's LJ switching function
  (`ACEMD_OPENMM_SWITCH=1`: OpenMM's), no LJ ramp, M-SHAKE water. `fastmode` (a run setting, off by default) adds
  the approximations that failed a test at the time: the LJ ramp and the 7.5 A prolate direct space.
- The library and its C functions keep the prefix `acemd5` (`libacemd5.so`, `acemd5_create`, ...): ACEMD 5 loads this
  library unchanged.

## Pitfalls already found (keep them fixed)

- OpenMM's `setVelocitiesToTemperature` shifts velocities by -dt/2 F/m for LangevinMiddle; the engine does the same
  for velocities drawn from a temperature.
- M-SHAKE must iterate one step past its tolerance (stopping at the tolerance drains energy in NVE).
- More than two queued launches of the same CUDA graph exec crashed intermittently (illegal address); launches are
  bounded at depth 2 (`ACEMD_GRAPH_DEPTH`).
- The barostat can replace `nonbonded_` (cell-grid rebuild): never cache pointers from it across steps (a cached
  rebuild flag was the rare anisotropic-barostat crash). Stress test: `ACEMD_DEBUG_FORCE_REBUILD=2`.
- The host split lo = (float)(x - (float)x) was optimized to zero: use a volatile (mixed precision).
- The BCC mesh leaked energy with an LJ cutoff above 9 A; the prolate mesh is used there.
- `Restraints::compute` clears the external-force buffer: anything else adding to it must run after it.
- Rigid water: prmtops written by ParmEd from flexible-water OpenMM systems lack the HW-HW bond, so OpenMM's
  rigidWater leaves their H-O-H angle flexible; `complete_rigid_water` (tests/test_force_accuracy.py) adds the
  missing H-H constraint (the prmtops of `inputs` are such files).
- Force accuracy: `tests/test_force_accuracy.py` requires a step-0 relative RMS force error <= 1e-3 against
  converged PME (constraint directions removed) for the default settings; run it after any mesh/cutoff change.
- `tests/test_minimizer_and_io.py` checks CG minimization on DHFR and TYK2. It also checks deterministic
  mixed precision continuation and XTC coordinates, frame times, and box vectors on small orthorhombic and
  triclinic water boxes. The flexible TIP3P and DHFR cases use 1 fs, and a constrained DHFR case uses 0.5 fs.

## Open work

**Features without a test here.** The checks cover AMBER force fields with three-site water in rectangular boxes of
62 to 109 A, PME with a 9 A cutoff, Langevin NVT and NVE at 4 and 2 fs, in mixed and single precision. The engine
also implements what follows, and nothing in this repository would notice if a change broke it. A pull request that
adds such a test (a measurement against OpenMM with a limit, as in `tools/check.py`) is as welcome as one that adds
speed, and until a feature has a test, leave its code path as it is:

- CHARMM terms: Urey-Bradley, CMAP, harmonic impropers, NBFIX (tabulated LJ);
- non-periodic systems and triclinic or small periodic configurations beyond the tested water boxes;
- boxes outside the two-mesh scheme (longer than 113 A, elongated), cutoffs other than 9 A;
- the Monte Carlo barostats (isotropic, anisotropic, membrane);
- implicit solvent (HCT, OBC1, OBC2);
- virtual sites (four-site water);
- positional restraints and the repulsion force (`restraints.cu`; the binding here does not pass them);
- flexible models and time steps beyond the tested cases;
- deterministic continuation with cell lists, `fastmode`, LJ-PME.

**Open problems.** The cause of ApoA1's energy drift at 4 fs; why ApoA1 gains less over OpenMM than the proteins do; two-mesh grids
larger than 32^3 for larger boxes; the prolate mesh for boxes the two meshes do not cover; the thermostatted step.
