# The engine: what to know before changing it

Where the engine stands, what has already been measured, how the code fits together, the pitfalls already found and
the open work. The rules for contributing are in [AGENTS.md](../AGENTS.md); the build and the checks are in
[README.md](../README.md). Paths are relative to the repository root.

## Where the engine stands (the tag `reference-2`, NVIDIA L40S)

3.8 to 4.4 times OpenMM in single precision on DHFR, TYK2 and BACE (24,000 to 70,000 atoms); step-0 force error
2.9e-4 to 3.7e-4. On ApoA1 (92,224 atoms, 108.9 A box, `--systems apoa1`): 3.7 times OpenMM, force error 3.4e-4.
README.md has the table and paper/paper.pdf the measurements. Known differences from a clean run of the tests:

- ApoA1's NVE drift at 4 fs is +0.018 kcal/mol/atom/ns, nine tenths of the limit (the proteins: +0.006 to +0.010). It
  is the same with the prolate mesh, B-spline PME and three two-mesh radii, so it is not the long-range method; at
  2 fs it is +0.0003.
  The cause is not known (ApoA1 is the only system with lipids).
- The force errors are at 0.6 to 0.8 of their limits (step 0: 61-77 %; applied force: 61-80 %). Before #77 they
  were at 0.4 to 0.6: part of its gain is accuracy margin spent.
- The LJ switching function is not OpenMM's: the test systems use the compact C2 switch (below), other Systems
  CHARMM's. Step-0 energies differ from OpenMM by 1e-5 to 3.4e-4 (relative), inside the limit.
  `ACEMD_OPENMM_SWITCH=1` gives OpenMM's and turns off the paths added by #77 (mesh refinement, compact switch,
  third travel class); before them it cost 1-4 % in speed.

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
  This scan was made before #77, with 32^3 points per mesh: ApoA1 was then at 2.5 times OpenMM, against 3.2 to 3.7
  on the proteins. With the finer meshes of #77 ([BCC refinement](BCC_REFINEMENT.md)) it runs on 48^3 with a 5.72 A
  cutoff, at 3.7 times.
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
  OpenMM is smaller there (3.7 times on ApoA1, against 3.8 to 4.4 on the proteins).
- Larger boxes. Since #77 the setup also fits 40^3 and 48^3 two-mesh grids and takes one if its model error is no
  larger and a model of the work predicts a gain of at least 8 % ([BCC refinement](BCC_REFINEMENT.md)): BACE runs on
  40^3 and ApoA1 on 48^3. Grids beyond 48^3 and spacings outside 1.75-2.9 A have not been tried.
- Boxes the two-mesh scheme does not cover at all (longer than 113 A, elongated, triclinic, cutoffs above 9 A) use
  the prolate mesh or B-spline PME: STMV, Cellulose, membrane systems. The prolate mesh has had little tuning.

## Build and test

```bash
./build.sh                                            # build/libacemd5.so (CUDA_ARCHITECTURES=89 default, JOBS=8)
cmake --build build --parallel 8                      # incremental rebuild
python tools/check.py --quick                         # every check on TYK2, about 2 minutes
python tools/check.py --systems apoa1,dhfr_ortho      # any of dhfr, dhfr_ortho, tyk2, bace, apoa1
python tests/test_force_accuracy.py                   # step-0 force error only, all five systems
c++ -std=c++17 -O3 -Isrc tests/test_bcc_ortho.cpp src/{prolate,bcc_ortho,log}.cpp -o /tmp/t && /tmp/t   # mesh design, no GPU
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
  edges up to 113 A; see [BCC refinement](BCC_REFINEMENT.md) for the optional finer automatic grids; LJ-PME's dispersion on the same mesh by `bcc_design.cpp`), prolate ESP (`pme.cu` +
  `prolate.cpp`), B-spline PME (`disp_pme.cu`, also for triclinic and small boxes). Nonbonded: NT cell lists with
  fused list rebuilds, LJ-role travel classes, Coulomb-only rows and a triangular LJ table (`nonbonded.cu`),
  all-pairs kernel for small, triclinic and non-periodic systems.
- Precision: positions are float (+ float low words in mixed precision), forces float, energies double.
- The defaults: force-budget BCC cutoff with the composed near split, CHARMM's LJ switching function
  (`ACEMD_OPENMM_SWITCH=1`: OpenMM's), and M-SHAKE water. The ordinary LJ pairs can use the compact C2
  switch described below. `fastmode` (a run setting, off by default) adds
  the approximations that failed a test at the time: the LJ ramp and the 7.5 A prolate direct space.
- The library and its C functions keep the prefix `acemd5` (`libacemd5.so`, `acemd5_create`, ...): ACEMD 5 loads this
  library unchanged.

### Owner tiles for bonded forces and topology corrections

On eligible fixed-box, orthorhombic BCC runs, one CUDA block can own the bonded and sparse non-rigid correction
forces for each 64-atom tile in original topology order. Bonded geometry is evaluated in each tile that needs it,
but each result is written only by the block that owns the destination atom. The correction force keeps the
original exclusion and 1–4 interaction, cutoff, and switch. Neither part needs the cell list, so the block can
start after constrained drift and coordinate wrapping while cells and the mesh are updated. The energy-observation
path still uses the separate force groups. Combined forces are used only in the force-only path.

This path requires the sparse correction route and Ada hardware, enough topology-active blocks to cover all SMs,
and at most two geometry evaluations per bonded term on average. Set `ACEMD_BONDED_OWNER=0` to keep the
standalone sparse correction kernel, or `=1` to use shared floating-point atomics. The default `=2` uses two
bounded 32-bit shared integer sums with units of 2^-12 and 2^-24. The setup checks the number of bonded terms
that can write to any one atom, and force vectors large enough to threaten the bound fall back to floating point.
The correction sums remain floating point. The tile path does not change the coordinate or energy writers.

The Ada setup first tries 64 destinations per block with four term-evaluation warps. If the populated ranges
cannot fill an SM wave, or term duplication exceeds twice the original list, setup may try 32 destinations
with four warps, then 16 with two warps. Each fallback must satisfy the same work and wave limits and the
bounded fixed-point force budget. The 32-atom path shares the original `float4` positions, with 8-bit local atom
IDs. The 16-atom path shares wrapped edge displacements and squared norms, with a direction bit for the
reverse displacement. Both cache at most 128 entries per block and recompute the same bonded force laws.
If no complete plan fits, the non-owner path is used. `ACEMD_BONDED_OWNER=0` disables ownership;
`ACEMD_BONDED_OWNER=1` keeps only the 64-atom floating-point owner path.

### Compact C2 switch for ordinary Lennard-Jones pairs

On the switched LJ path (orthorhombic BCC PME, so cutoffs up to 9 Å, with at least 80% of the sum of squared charges
in neutral rigid three-site waters), the engine may shorten the ordinary LJ support by 40 % of the switch width (to
8.4 Å for a 7.5–9 Å switch). It leaves established fastmode and explicit OpenMM switching unchanged. This optimization does not apply to CHARMM,
barostats, virtual sites, LJ-PME, or other untested force paths. Use `ACEMD_NO_C2_LJ=1` to disable it.

With original switch width `w`, the candidate switch begins `w/30` before the original onset and ends `0.4w`
before the original cutoff. Let `u` be the fractional distance through this new band in inverse squared distance,
clipped to [0, 1]. The bare LJ force is multiplied by `(1-u)^2 * (1+2u+u^2*(c0+c1*u))`. The two coefficients are
fitted to minimize the isotropic LJ force RMS increment relative to OpenMM's quintic switch, using the System's
LJ pair-type counts, LJ coefficients and box volume. The fit preserves the homogeneous-mixture energy moment
for non-excluded pairs. The potential is an analytic primitive of the force (zero at the outer cutoff) and is
C2 at the band's ends. The original long-range correction and the cutoff and switch on excluded and scaled
1–4 pairs are unchanged. The engine uses the candidate only if its estimated RMS increment is at most
0.0072 kcal/mol/Å and its cutoff is outside the Coulomb cutoff. This spatial model is a screening estimate, not
an error bound for arbitrary positions.

### Shared J anchors during fused pair-list rebuilds

The fused tensor rebuild can pack each J anchor once for all two to four I-set warps in the cell block.
After the I fragments are in registers, reuse the original builder scratch for the packed J fragments;
the square LJ table temporarily holds each J entry's rank, stencil slot, force-stage index and type.
The usual barrier separates that metadata from LJ-table initialization. The cache requires short-range
Coulomb, compact C2 LJ, the three-role traversal with Coulomb-only rows, and standalone or owner-tiled
corrections. It falls back to the original builder for unused, oversized or out-of-domain tiles and on
other force paths. The packed list format, arithmetic and cutoff predicates are unchanged.
Set `ACEMD_NO_J_ANCHOR_CACHE=1` to disable the cache for comparison.

### C2 force in the complementary coordinate

The cached fused tensor force-only path can compute `v = 1-u` directly with a saturated FMA.
It uses the same cubic in the `v` basis and combines `r^-8 * v^2` as `(r^-4 * v)^2`.
Setup bounds the change from the real normalized radial multiplier from coefficient conversion
and binary32 evaluation at a common inverse squared distance. It checks normalization at `v=1`
and positivity of the rounded cubic. The optimization is used only when the bound is below `5e-5`;
otherwise the original evaluation is used. This is an arithmetic bound, not a bound on total force
error. Cutoff tests, the C2 fit and the analytic energy primitive are unchanged. Other force paths
also keep the original evaluation. Set `ACEMD_NO_C2_V_EVAL=1` to disable it for comparison.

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

**Cached SI4 gather on Ada.** The exact-moment BCC force-only gather can use a small device-built launch plan
for the existing fixed-box cell bricks. Only cell IDs and the exact FP32 raw/wrapped mesh origins are cached;
cell occupancy, positions and atom IDs are always current. Threads preload the unchanged lattice tile with
8-byte asynchronous copies of aligned z pairs. The tile includes optional padding to align the origin,
then producers wait and synchronize the CTA once before interpolation. The stencil,
weights, accumulation order, and force layout are unchanged. Force-and-energy gathers, unsupported modes and
geometries, and non-Ada devices keep the existing kernel. Set `ACEMD_NO_GATHER_PLAN=1` for comparison.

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

**Open problems.** The cause of ApoA1's energy drift at 4 fs; two-mesh grids beyond the current spacing domain;
the prolate mesh for boxes the two meshes do not cover; the thermostatted step.
