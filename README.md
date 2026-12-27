# Quantum Optimization for Reciprocal Structures

Analysis code, data and results for

> N. Praphaphankul. *When does annealing help in the discrete design of reciprocal frames?* Manuscript, 2026.

Reciprocal frames are assemblies of short beams that support each other in closed chains. This repository sizes their members from a catalogue of eight circular hollow sections. Compliance is linearised around the current design, which turns the choice of sections into a quadratic unconstrained binary optimisation (QUBO) problem. Simulated annealers, descents and an exact minimiser solve this problem in the same loop, so their contribution can be separated from that of the linearised model. No quantum hardware is used.

## Install

Python 3.11 or later.

```bash
python3 -m pip install -r requirements.txt
```

```bash
python3 src/test_solvers.py
```

The self-test takes about one minute. OpenSeesPy is needed only for `src/opensees_check.py`.

## Example: size a structure

```python
import sys; sys.path.insert(0, 'src')
import numpy as np, fast_kernels as fk
from structures import make_case, random_init
from uniform_benchmark import loop

model, load = make_case('dome')                    # square, hexagonal, dome, vault or bridge
fe = fk.FastFE(model, load)
target = 0.6 * fe.mass(np.full(fe.ng, 7))          # 60 percent of the heaviest design
designs = loop('exact_kick', fe, target - fe.link_mass, 20., 0, random_init(0, fe.ng), move=1)   # exact with restarts, steps of one section
in_band = [x for x in designs if abs(fe.evaluate(x)[1] / target - 1) <= 0.05]
best = min(in_band, key=lambda x: fe.evaluate(x)[0])
print(best, 'compliance %.1f J, mass %.0f kg' % fe.evaluate(best)[:2])
```

`nexorade.py` builds square, hexagonal, dome and vault nexorades for other sizes and engagement ratios; `nexorade.check(model)` verifies that beams are straight and bearings are in order.

## Studies

Run from the repository root. Results are written to `results/`.

| Study | Script | Result files |
|---|---|---|
| Sizing benchmark: 11 methods, 5 structures, 4 penalty weights, 30 seeds | `uniform_benchmark.py <case> [first last]`, then `uniform_benchmark.py merge` | `<case>.json` |
| Medians, quartiles and tests | `uniform_statistics.py` | `summary.json` |
| Fan with 512 designs, compared with full enumeration | `small_instance.py` | `small.json` |
| Near-uniform designs without optimisation | `uniform_design.py` | `uniform_design.json` |
| Reference designs by exchange descent | `reference_designs.py <case>` | `reference_<case>.json` |
| Loops started from a uniform design | `uniform_start.py <case>` | `start_<case>.json` |
| Comparison at equal mass and without excess mass | `mass_effect.py` | `mass_effect.json` |
| One exact update from good designs | `fixed_point.py` | `fixed_point.json` |
| Restart rule added to other solvers; time of the exact minimiser | `restart_study.py <case>` | `restart_<case>.json` |
| Sizing loops with steps of up to one and three sections | `move_limit.py <case> <limit> <method> [uniform]` | `move/<case>_<limit>_<start>_<method>.json` |
| Comparison of all loops at the three move limits | `move_summary.py` | `move_summary.json` |
| Sensitivity to connectors, eccentricity and mass target | `robustness.py <case> <0-5>` | `sensitivity_<case>_<n>.json` |
| Deflection, stress, buckling and connector forces | `engineering_checks.py <case>` | `eng_<case>.json` |
| Bridge under two load cases, connector stiffness and engagement ratio | `engineering_checks.py bridge2`, `bridge_mechanism.py` | `eng_bridge2.json`, `bridge_mechanism.json` |
| Engagement ratio at equal mass and energy shares | `engagement_sweep.py <case>`, `energy_shares.py` | `sweep_<case>.json`, `energy_shares.json` |
| Verification against OpenSees and nonlinear path of the bridge | `opensees_check.py linear`, `opensees_check.py nonlinear bridge` | `opensees.json`, `opensees_nl.json` |

`run_all.sh` runs everything in order. On a desktop computer with four parallel processes the studies take a few hours.

## Author

Nitipong Praphaphankul, Department of Architecture, Faculty of Architecture, Chulalongkorn University, Bangkok, Thailand. Citation data are in `CITATION.cff`.

## Licence

MIT, see `LICENSE`.
