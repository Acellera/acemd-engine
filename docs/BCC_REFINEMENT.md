# Refining the two-coset Coulomb mesh

For supported water-rich, fixed orthorhombic boxes, the ordinary automatic
BCC setup first picks the same 32³ split as before. It then considers a
40³ or 48³ grid, still with four-point moment-exact assignment on each
coset. The aim is to trade a little more reciprocal work for a shorter
Coulomb neighbor list. This selector does not choose the LJ cutoff or
switch; the optional compact C2 switch is screened separately.

Each candidate uses a direct-space radius of 2.52 times its coarsest mesh
spacing. The fit uses the physical cell, the charge-square-weighted fraction
and geometry of rigid three-site solvent, and the same analytic force-error
model as the initial BCC setup. The candidate must remain in the existing
1.75–2.9 Å spacing domain and cannot exceed either the initial predicted RMS
force error or 0.009 kcal/mol/Å. These are model estimates, not bounds on the
error of a particular configuration.

A setup-time work estimate distinguishes charge-only and LJ-active pairs using
the topology's type populations and nonzero entries in its LJ table. For each
class, the expected number of neighbor pairs in a homogeneous mixture scales
as its list sphere volume times the square of the particle count divided by
box volume. The mesh estimate has a per-particle assignment term and an
`N³ log2(N)` transform term. The work proxy takes the maximum of the direct
and mesh estimates, plus a small direct term for list rebuilds. A refinement
must reduce predicted work by at least 8% relative to the initial split.
There is no input-name dispatch or timing-based choice of Hamiltonian. The
existing mesh paths for LJ-PME, box changes, custom cutoffs and other features
outside the checked domain are unchanged.

The force-only convolution packs the two real meshes as one complex mesh.
Each FFT line uses a register radix-5 or radix-3 pass and an 8- or 16-lane
subwarp pass. Shared transposes join the two inner-axis FFTs; the middle
kernel transforms the outer axis in groups containing both a frequency and
its conjugate, applies the same two-coset influence as cuFFT, then transforms
back. The final kernel reverses the inner axes and unpacks the cosets. Energy
steps still use the cuFFT reference path. The tiled spread and gather use
the existing conservative brick bound, with a dynamic scatter and uncached
gather when the brick is larger than the specialized tiles. This changes
neither the assignment weights nor their analytical adjoint.
