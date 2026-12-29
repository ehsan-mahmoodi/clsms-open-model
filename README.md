# Closed-loop split-merge maintenance systems: companion materials

Companion materials for the paper *Simulation-Based Knowledge-Driven Optimization for Configuration of Closed-Loop Split-Merge Systems* (E. Mahmoodi, M. Fathi, J. Bernedixen, A.H.C. Ng; under review).

![Animated shop floor with seven module lines, products waiting for modules, reassembly, and products in service](docs/floor.png)

**Watch the animation:** https://clsms-open.happyground-97db4f09.newzealandnorth.azurecontainerapps.io
(The server sleeps when idle, so the first visit can take up to a minute.)

## About the animation

> **The animation is for viewing only. It is not the model used in the paper.**

The study was carried out entirely with a simulation model in inFACTS Studio. That model and the data of the industrial partner are confidential and cannot be shared.

The animation gives readers an impression of how such a system works: products return from service, are split into seven modules, the modules pass through their own maintenance lines, and products are reassembled. It is a recording of one simulated year of the base case, made with a separate illustrative model with synthetic parameters. That model is simpler than the inFACTS Studio model, is not calibrated to the industrial case, and responds differently to the decision variables.

The animation is therefore not suited to reproducing, checking, or comparing the results of the paper, or to optimization. The illustrative model is not distributed.

## Algorithms

The folder [`algorithms`](algorithms) contains a Python version of KQLG-VNS, its ablation variants (VNS, K-VNS, KG-VNS), and the NSGA-II, MO-DE, and MO-PSO baselines. It is separate from the animation and does not depend on a particular simulation model: the user describes the module lines and supplies an evaluation function.

> **This version was written from the description in the paper. It is not the code used in the study,** which is connected to inFACTS Studio.

Where the paper leaves a detail open, the choice made here is marked `Choice:` in the code. Results depend on the evaluation model and can differ from those in the paper, including the ranking of the algorithms.

```python
from algorithms import Problem, optimize

problem = Problem(lines, upper_bounds, evaluate, delay_limit=3)   # see example.py for the format
result = optimize("KQLG-VNS", problem, evaluations=20000, replications=5, seed=1)
```

| File | Content |
|---|---|
| [`algorithms.py`](algorithms/algorithms.py) | The algorithms; only the Python standard library is needed |
| [`example.py`](algorithms/example.py) | A small example with a made-up evaluation function |
| [`test_algorithms.py`](algorithms/test_algorithms.py) | Self-check |

### Versions of the initial solutions

Different versions of the initial solutions have been added, so that they can be checked on different problems if required:

| Version | Call | Initial solutions |
|---|---|---|
| Knowledge-based (default, as described in the paper) | `optimize("KQLG-VNS", problem)` | 180 combinations of the knowledge-based rules |
| Knowledge-based and random | `optimize("KQLG-VNS", problem, random_start=180)` | The same 180 combinations and 180 randomly generated solutions; any other number can be chosen |

The second version is intended for problems in which the rules generate a limited number of different combinations, for example when the bounds are tight. It is an addition to the version described in the paper. All initial solutions count toward the evaluation budget. The option also works for K-VNS and KG-VNS.

## Materials from the paper

| Material | File |
|---|---|
| Upper bounds of the 81 problem instances | [`instances.csv`](paper/instances.csv) |
| Tuned parameter values and experimental settings | [`settings.json`](paper/settings.json) |
| Instance-level results (Appendix B) | [`table_ablation.csv`](paper/table_ablation.csv), [`table_comparison.csv`](paper/table_comparison.csv), [`table_termination.csv`](paper/table_termination.csv) |
| Statistical analysis | [`statistics.py`](paper/statistics.py) |

`python paper/statistics.py` (needs numpy and scipy) recomputes the Friedman and Wilcoxon tests of the paper from the result files.

## Citation and license

Please cite the paper; the full reference will be added on publication. The files in this repository are released under the [MIT License](LICENSE).
