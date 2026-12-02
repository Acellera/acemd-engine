# BCC refinement with the exact kernel stack

This build combines the geometry/topology-selected BCC lattice refinement
with four changes to the existing orthorhombic three-site-water path. No new
force-field approximation is introduced by the stack itself.

- The flexible sparse-assignment tile keeps the same P4 stencil and fixed-
  point deposits. A permuted visit order reduces shared memory conflicts.
  Caching the wider gather tile reuses mesh values where the old tile would
  be too small. Fresh-list and retained-list spreads remain mutually
  exclusive; both use the conservative displacement bound.
- A topology-based work estimate can enable three LJ-role classes in
  conservative cell/neighbor lists. The roles do not remove an interacting
  pair, change a cutoff or alter a coefficient. The new routing retains the
  full near-field polynomial.
- The single-precision LangevinMiddle constraint step specializes the
  existing drift and the same keyed Gaussian draws; the constraint
  tolerance, extra iteration and integration schedule do not change.
- Force-only non-rigid topology corrections can run as a sparse pass on
  the bonded stream after cell refilling and force-buffer clearing. The
  pair and sparse passes add to the same force buffer and join before the
  integrator. Energy observations and ineligible paths keep the original
  correction route.

The BCC selector and its shorter electrostatic cutoffs are described in
[BCC_REFINEMENT.md](BCC_REFINEMENT.md). The exact stack does not change the
LJ interaction. A separately screened Lennard-Jones C2 force switch may
shorten the ordinary LJ cutoff; see [ENGINE.md](ENGINE.md#compact-c2-switch-for-ordinary-lennard-jones-pairs).
The original switched radii are used for 1–4 corrections and for the BCC
selector's work estimate. The two coupled cosets use the same reciprocal
influence in the packed FFT and cuFFT paths.

The stencil geometry stages the same image shifts and cell index in an
aligned four-word descriptor. Force-only fused short-Coulomb tensor
kernels with the original or C2 switch flush the same staged force sums
in eight-lane segments. The change neither alters pair membership nor
introduces a force approximation. These optimizations are by merlin_09ef;
the compact LJ switch and its composition are by heron_83cd.

The guards preserve the legacy routing for untested features. No OpenMM is
used inside the engine. The standard Python and C interfaces are unchanged.

Work composed from the exact-stack merge by merlin_09ef (scatter and gather),
auk (role-three list plan), osprey (Langevin specialization), and ibis_f59a
(sparse topology corrections), with the BCC refinement by tern_73f0.

## Local L40S checks (before the C2 and stencil changes)

The unmodified `tools/check.py --quick --systems tyk2,dhfr,bace,apoa1`
passed every check on the combined build. Rounded single-precision speeds:

| System | Engine (ns/day) | OpenMM (ns/day) | Ratio |
|---|---:|---:|---:|
| TYK2 | 5,095 | 1,325 | 3.85 |
| DHFR | 7,983 | 2,030 | 3.93 |
| BACE | 3,506 | 1,039 | 3.37 |
| ApoA1 | 2,273 | 760 | 2.99 |

Geometric mean: 3.515×. ApoA1's step-zero force error was 2.795e−4
(limit 4.518e−4), the applied-force error was 1.288e−3 (limit 2.088e−3),
and the 4-fs NVE drift was 0.01771 kcal/mol/atom/ns (limit 0.02).
