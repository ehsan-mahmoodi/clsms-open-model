"""Recompute the instance-level tests of the paper from table_ablation.csv and table_comparison.csv.

Friedman test and Kendall's W over the four algorithms, and Wilcoxon signed-rank tests with Holm adjustment over nine
comparisons; r is the matched-pairs rank-biserial correlation. Requires numpy and scipy. Run: python paper/statistics.py
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != HERE]  # this file must not shadow the statistics module

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402


def analyze(file, algorithms, pairs):
    rows = list(csv.DictReader(open(HERE / file, encoding="utf-8")))
    lines, p_values = [], []
    for metric, sign in (("HV", 1), ("IGD", -1), ("SP", -1)):
        data = {a: sign * np.array([float(r[f"{metric}_{a}"]) for r in rows]) for a in algorithms}
        chi2, _ = stats.friedmanchisquare(*data.values())
        print(f"{metric}: Friedman chi2 = {chi2:.1f}, Kendall's W = {chi2 / (len(rows) * (len(algorithms) - 1)):.2f}")
        for worse, better in pairs:
            d = data[better] - data[worse]
            ranks = stats.rankdata(abs(d[d != 0]))
            r = (ranks[d[d != 0] > 0].sum() - ranks[d[d != 0] < 0].sum()) / ranks.sum()
            p_values.append(stats.wilcoxon(d).pvalue)
            lines.append(f"  {metric:3s} {better} vs {worse:8s} better on {int((d > 0).sum())}/{len(rows)}  r = {r:.3f}")
    order, running, adjusted = np.argsort(p_values), 0.0, [0.0] * len(p_values)
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - k) * p_values[i]))
        adjusted[i] = running
    for line, p in zip(lines, adjusted):
        print(f"{line}  Holm-adjusted p = {p:.1e}")


print("Ablation study")
analyze("table_ablation.csv", ["VNS", "K-VNS", "KG-VNS", "KQLG-VNS"],
        [("VNS", "K-VNS"), ("K-VNS", "KG-VNS"), ("KG-VNS", "KQLG-VNS")])
print("\nComparison with baselines")
analyze("table_comparison.csv", ["KQLG-VNS", "NSGA-II", "MO-DE", "MO-PSO"],
        [(a, "KQLG-VNS") for a in ("NSGA-II", "MO-DE", "MO-PSO")])
