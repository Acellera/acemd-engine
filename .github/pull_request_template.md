<!-- See AGENTS.md: "The pull request". One change per pull request, from a branch of your fork. -->

## What changed, and why it is faster

Related issue, if any: #

## Measurements

GPU and driver:

Reference tag (AGENTS.md, "The goal"):

Gain over the reference on this GPU, per system and geometric mean over TYK2, DHFR, BACE and ApoA1 (the "Gain over
the baseline" line of `check.py`):

Output of `python tools/check.py --baseline <reference build>` (the full check, not `--quick`):

```text
```

## Generalization

<!-- Where the change applies and what happens elsewhere: other systems, time steps, GPUs (AGENTS.md, "Generalize"). -->

## Margins used

<!-- If the change touches forces, energies or the integrator: how much of each limit's margin it uses. -->

## Tried and dropped

<!-- What did not work on the way, with numbers. -->
