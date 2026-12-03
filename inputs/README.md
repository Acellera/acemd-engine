# Test systems

| System | Files | Atoms | Box (Å) | Source | Force field |
|---|---|---|---|---|---|
| TYK2 | `tyk2.prmtop`, `tyk2_tip3p.pdb` | 48,940 | 78.569 | Acellera | AMBER ff14SB + TIP3P |
| DHFR | `dhfr.prmtop`, `dhfr.pdb` | 23,558 (net charge −11) | 62.23 | OpenMM `examples/benchmarks/5dfr_solv-cube_equil.pdb` (MIT) | amber99sb + TIP3P, as OpenMM's `benchmark.py --test pme` |
| DHFR rect. | `dhfr_ortho.prmtop`, `dhfr_ortho.pdb` | 31,310 (net charge −11) | 84 x 66 x 60 | the DHFR protein above, re-solvated in a rectangular TIP3P box with OpenMM, minimised, 100 ps NVT | amber99sb + TIP3P |
| ApoA1 | `apoa1.prmtop`, `apoa1.pdb` | 92,224 (net charge −14) | 108.861 | OpenMM `examples/benchmarks/apoa1.pdb` (MIT), the ApoA1 benchmark of NAMD and of OpenMM's `benchmark.py --test apoa1pme` | amber14 ff14SB + lipid17 + TIP3P, as OpenMM's `benchmark.py` |
| BACE | `bace.prmtop`, `bace.pdb` | 69,983 | 88.546 | NVIDIA cuPotential `data/bace/solvated.pdb.gz` (Apache-2.0): the BACE protein of OpenFreeEnergy/openfe-benchmarks (MIT, notice below), solvated and equilibrated by NVIDIA | Amber14 (ff14SB) + TIP3P-FB, the water it was equilibrated with |

The tests read `<name>.system.xml.gz` (the OpenMM System) and `<name>.state.xml.gz` (positions with the constraints
applied, velocities at 300 K, box), written from these files by `python tests/test_force_accuracy.py --write-inputs`
(no GPU needed; the same OpenMM writes the same bytes). Every agent then runs the same System.

The DHFR, BACE and ApoA1 prmtops were written with ParmEd from the OpenMM force-field systems (created without
constraints and with flexible water). For ApoA1 the System built from the prmtop was compared with the one built
from OpenMM's force-field files: the same constraints and exceptions, parameters equal to the nine digits of the
file format, a potential energy within 0.004 kcal/mol of 322,000 and forces within 1e-7 (relative). They have no bond
between the water hydrogens; `tests/test_force_accuracy.py` builds every System with rigid water all the same
(`complete_rigid_water`). The files of the systems with OpenMM, NVIDIA and openfe-benchmarks sources keep their
licenses (MIT, Apache-2.0, MIT).

```text
openfe-benchmarks: MIT License, Copyright (c) 2022 Irfan Alibay

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
