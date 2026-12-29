"""Self-check on the made-up example. Run: python algorithms/test_algorithms.py"""
import random

from algorithms import BASELINES, VARIANTS, Search, dominates, optimize, seeds
from example import LINES, UPPER, toy_evaluate, toy_problem

p = toy_problem()
rules = seeds(Search(p, 1, 1, 1, random.Random(1)))
assert len(rules) == 180
for name in (*VARIANTS, *BASELINES):
    a, b = (optimize(name, toy_problem(), evaluations=500, replications=1, seed=3) for _ in range(2))
    assert a["history"] == b["history"] and a["evaluations"] == 500, name          # repeatable, budget respected
    assert a["front"], name
    for s in a["front"]:
        assert s.feasible and not any(dominates(q, s) for q in a["front"]), name
        assert all(lo <= v <= hi for lo, v, hi in zip(p.lower_bounds, s.x, p.upper_bounds)), name

seen = []
p.function = lambda x, n, seed: seen.append(x) or toy_evaluate(x, n, seed)
optimize("KQLG-VNS", p, evaluations=360, replications=1, random_start=180)
assert seen[:180] == [p.decode(x) for x in rules]                                 # the rules first, then the random solutions
assert len(seen) == 360 and sum(x in seen[:180] for x in seen[180:]) < 5

for wrong in (lambda: optimize("NSGA-II", p, 10, random_start=180), lambda: optimize("GA", p, 10), lambda: optimize("VNS", p, 0)):
    try:
        wrong()
    except ValueError:
        continue
    raise AssertionError("invalid input was accepted")
print("all checks passed")
