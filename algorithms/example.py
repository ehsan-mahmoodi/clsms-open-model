"""Small example with a made-up evaluation function. Run: python algorithms/example.py

The function below is invented to show the interface. It is not a maintenance system, and its results have no meaning.
For a real study, replace it with a call to a simulation model.
"""
import random

from algorithms import Problem, optimize

LINES = {
    "A": {"station_times": [2.0, 5.0, 3.0], "station_groups": [1, 1, 2], "demand_per_day": 0.5, "lead_days": 2.0},
    "B": {"station_times": [4.0, 2.0, 6.0, 3.0], "station_groups": [1, 2, 2, 3], "demand_per_day": 0.4, "lead_days": 3.0},
    "C": {"station_times": [3.0, 4.0], "station_groups": [1, 1], "demand_per_day": 0.3, "lead_days": 1.0, "buffers": False},
}
UPPER = {"buffers": 4, "operators": 4, "rop": 3, "roq": 3}


def toy_evaluate(x, replications, seed):
    rng = random.Random(seed)
    noise = 1 + sum(rng.gauss(0, 0.01) for _ in range(replications)) / replications
    utilization, lead = {}, {}
    for m, line in LINES.items():
        load = [line["demand_per_day"] * t / 8 / n for t, n in zip(line["station_times"], x["operators"][m])]
        utilization[m] = [min(0.99, v) for v in load]
        waiting = sum(v / b for v, b in zip(load, x["buffers"].get(m, [1] * len(load))))
        lead[m] = sum(line["station_times"]) / 8 + 5 * waiting
    stock = sum(x["rop"].values()) + 0.5 * sum(x["roq"].values())
    life = {"FIFO": 0.0, "MRL": 0.3, "MRLH": 0.5}[x["strategy"]]
    delay = max(0.0, max(lead.values()) - 0.4 * stock) * noise
    resources = sum(map(sum, x["operators"].values())) + 0.2 * sum(map(sum, x["buffers"].values()))
    return {"iat_days": (2 + life + 0.1 * stock - 0.05 * delay) * noise, "delay_days": delay,
            "maintenance_cost": 1000 * (100 + 4 * resources + 6 * stock + 20 * life) * noise,
            "utilization": utilization, "line_lead_days": lead}


def toy_problem():
    return Problem(LINES, UPPER, toy_evaluate, delay_limit=3)


if __name__ == "__main__":
    for name, option in (("KQLG-VNS", {}), ("KQLG-VNS", {"random_start": 180}), ("NSGA-II", {}), ("MO-DE", {}), ("MO-PSO", {})):
        result = optimize(name, toy_problem(), evaluations=1000, replications=2, seed=1, **option)
        print(f"{name} {option or ''}: {result['evaluations']} evaluations, {len(result['front'])} nondominated solutions")
