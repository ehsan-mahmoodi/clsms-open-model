"""KQLG-VNS, its ablation variants, and three baselines for closed-loop split-merge maintenance systems.

Written from the description in the paper (Algorithms 1 and 2, the tables of heuristics, operators, and tuned parameters).
This is not the code used in the study, which is connected to inFACTS Studio. No simulation model is included: describe the
lines and supply an evaluation function (see Problem and example.py). Where the paper leaves a detail open, the choice made
here is marked "Choice:".
"""
import math
import random
import time
from itertools import product

KNOWLEDGE_OPERATORS = ("BN-Realloc", "Var-Smooth", "Flow-Bal", "BN-Shift", "WIP-Bal", "Delay-Prior", "XL-Balance",
                       "ROP/ROQ", "RLH")
BASIC_OPERATORS = ("swap", "insert", "perturbation")
# variant: knowledge (K), granular filter (G), Q-Learning (QL), local search iterations
VARIANTS = {"VNS": (False, False, False, 10), "K-VNS": (True, False, False, 30), "KG-VNS": (True, True, False, 30),
            "KQLG-VNS": (True, True, True, 30)}
ARCHIVE_SIZE, NEIGHBORHOOD_SIZE = 180, 20
PHI_MIN, PHI_MAX, DECAY = 0.1, 0.9, 0.01
ALPHA, GAMMA, EPSILON = 0.1, 0.9, 0.1
DELTA_MIN, DELTA_MAX = 5, 30            # Choice: stagnation thresholds; the paper gives the rule, not the values.


# ---------------------------------------------------------------- solutions
class Problem:
    """max mean inter-arrival time, min maintenance cost, subject to a limit on the mean delay.

    lines: {name: {"station_times": [...], "station_groups": [...], "demand_per_day": ..., "lead_days": ..., "buffers": True}}
        demand and lead time are estimates for the reorder-point rules; "buffers": False leaves out the buffer variables.
    upper: upper bounds {"buffers": ..., "operators": ..., "rop": ..., "roq": ...}; all lower bounds are 1.
    evaluate(configuration, replications, seed): returns a dictionary with iat_days, maintenance_cost, delay_days,
        utilization {line: [one value per station]}, and line_lead_days {line: value}. The configuration has the keys
        buffers and operators {line: [...]}, rop and roq {line: value}, and strategy.
    """

    STRATEGIES = ("FIFO", "MRL", "MRLH")

    def __init__(self, lines, upper, evaluate, delay_limit):
        for m, line in lines.items():
            if min(line["station_times"], default=0) <= 0 or len(line["station_groups"]) != len(line["station_times"]):
                raise ValueError(f"line {m}: every station needs a positive time and a group")
        self.lines, self.upper, self.function, self.delay_limit = lines, upper, evaluate, delay_limit
        self.buffer_lines = [m for m in lines if lines[m].get("buffers", True)]
        stations = lambda m: range(len(lines[m]["station_times"]))
        self.variables = [("buffers", m, k) for m in self.buffer_lines for k in stations(m)]
        if len(lines) < 2 or len(self.variables) < 2:
            raise ValueError("the problem needs at least two lines and two buffer variables")
        self.variables += [("operators", m, k) for m in lines for k in stations(m)]
        self.variables += [("rop", m, None) for m in lines] + [("roq", m, None) for m in lines]
        self.lower_bounds = [1] * len(self.variables) + [0]
        self.upper_bounds = [upper[d] for d, _, _ in self.variables] + [2]

    def decode(self, vector):
        """Decision vector (integers; the last entry is the reassembly strategy) -> configuration."""
        x = {"buffers": {}, "operators": {}, "rop": {}, "roq": {}, "strategy": self.STRATEGIES[vector[-1]]}
        for (d, m, k), v in zip(self.variables, vector):
            if k is None:
                x[d][m] = v
            else:
                x[d].setdefault(m, []).append(v)
        return x

    def random(self, rng):
        return [rng.randint(lo, hi) for lo, hi in zip(self.lower_bounds, self.upper_bounds)]


class Solution:
    __slots__ = ("x", "iat", "cost", "delay", "feasible", "stats")

    def __init__(self, x, result, delay_limit):
        self.x, self.iat, self.cost, self.delay = x, result["iat_days"], result["maintenance_cost"], result["delay_days"]
        self.feasible = self.delay <= delay_limit
        self.stats = {"utilization": result["utilization"], "lead": result["line_lead_days"]}


def dominates(a, b):
    return a.iat >= b.iat and a.cost <= b.cost and (a.iat, a.cost) != (b.iat, b.cost)


def constrained_dominates(a, b):
    if a.feasible != b.feasible:
        return a.feasible
    return dominates(a, b) if a.feasible else a.delay < b.delay


def crowding(front):
    distance = {id(s): 0.0 for s in front}
    for key in (lambda s: s.iat, lambda s: s.cost):
        order = sorted(front, key=key)
        width = key(order[-1]) - key(order[0]) or 1.0
        distance[id(order[0])] = distance[id(order[-1])] = math.inf
        for a, b, c in zip(order, order[1:], order[2:]):
            distance[id(b)] += (key(c) - key(a)) / width
    return distance


def nondominated(solutions, size=ARCHIVE_SIZE):
    unique = list({(s.iat, s.cost): s for s in solutions if s.feasible}.values())
    front = [s for s in unique if not any(dominates(q, s) for q in unique)]
    while len(front) > size:
        distance = crowding(front)
        front.remove(min(front, key=lambda s: distance[id(s)]))
    return front


class Search:
    """Evaluation counter, budget, archive, and convenience access to the decision vector."""

    def __init__(self, problem, evaluations, seconds, replications, rng):
        self.p, self.rng, self.replications = problem, rng, replications
        self.limit, self.seconds, self.start = evaluations, seconds, time.time()
        self.nfe, self.archive, self.history = 0, [], []
        self.index = {v: i for i, v in enumerate(problem.variables)}
        self.lines = problem.lines
        self.k = {m: len(line["station_times"]) for m, line in self.lines.items()}

    def done(self):
        return self.nfe >= self.limit or time.time() - self.start >= self.seconds

    def progress(self):
        return min(1.0, max(self.nfe / self.limit, (time.time() - self.start) / self.seconds))

    def evaluate(self, x):
        """One candidate evaluation. Every replication gets a new random-number stream, as in the paper."""
        s = Solution(list(x), self.p.function(self.p.decode(x), self.replications, self.rng.randrange(2 ** 30)), self.p.delay_limit)
        self.nfe += 1
        self.history.append((s.iat, s.cost, s.delay))
        return s

    def store(self, solutions):
        self.archive = nondominated(self.archive + solutions)

    def at(self, d, m, k=None):
        return self.index[d, m, k]


# ---------------------------------------------------------------- knowledge-based initialization
def seeds(s):
    """The 5 x 4 x 3 x 3 = 180 combinations of buffer, resource, pull, and reassembly rules."""
    ub = s.p.upper
    level = lambda share, top: max(1, min(top, round(1 + share * (top - 1))))

    def buffer_rule(rule, m):
        n, t = s.k[m], s.lines[m]["station_times"]
        mid, worst = (n - 1) / 2 or 1, t.index(max(t))
        edge = [abs(i - mid) / mid for i in range(n)]
        # Choice: VAR takes the spread of a station's processing time as proportional to its mean.
        return {"UNI": [1.0] * n, "BOW": edge, "IBW": [1 - e for e in edge],
                "BOT": [max(0.0, 1 - abs(i - worst) / 3) for i in range(n)], "VAR": [v / max(t) for v in t]}[rule]

    def resource_rule(rule, m):
        n, t = s.k[m], s.lines[m]["station_times"]
        if rule == "SKL":                 # Choice: instead of a skill matrix, the stations of a group share a skill.
            group = s.lines[m]["station_groups"]
            total = {g: sum(v for v, h in zip(t, group) if h == g) for g in group}
            return [total[g] / max(total.values()) for g in group]
        return {"EQL": [1.0] * n, "WIP": [v / max(t) for v in t], "BOT-OP": [1.0 if v == max(t) else 0.5 for v in t]}[rule]

    def pull_rule(rule, m):
        demand = s.lines[m]["demand_per_day"]
        mean = demand * s.lines[m]["lead_days"]
        if rule == "EOQ":                 # Choice: ordering cost equal to the holding cost of ten module-days.
            return mean, math.sqrt(2 * demand * 10)
        # Choice: Poisson demand with a service level of 95% for SL, and a container of two modules for DD.
        return (mean + 1.645 * math.sqrt(mean), 1) if rule == "SL" else (math.ceil(mean), 2)

    out = []
    for b, r, h, pi in product(("UNI", "BOW", "IBW", "BOT", "VAR"), ("EQL", "WIP", "BOT-OP", "SKL"), ("EOQ", "SL", "DD"), range(3)):
        x = [1] * len(s.p.variables) + [pi]
        for m in s.lines:
            for k, share in enumerate(resource_rule(r, m)):
                x[s.at("operators", m, k)] = level(share, ub["operators"])
            if m in s.p.buffer_lines:
                for k, share in enumerate(buffer_rule(b, m)):
                    x[s.at("buffers", m, k)] = level(share, ub["buffers"])
            for d, v in zip(("rop", "roq"), pull_rule(h, m)):
                x[s.at(d, m)] = max(1, min(ub[d], round(v)))
        out.append(x)
    return out


# ---------------------------------------------------------------- moves: ranked lists of {variable: change}
def ranked_moves(s, sol, operator):
    """Candidate moves of a knowledge-guided operator, most promising first.

    Choice: utilization by station and lead time by line stand in for blocking, work-in-process, and the contribution of a
    line to customer delay.
    """
    x, ub, util, lead, moves = sol.x, s.p.upper, sol.stats["utilization"], sol.stats["lead"], []
    can_take = lambda i: x[i] > 1
    room = lambda i, d: x[i] < ub[d]

    def shift(d, m, a, n, b, score):      # move one unit of d from station a of line m to station b of line n
        i, j = s.at(d, m, a), s.at(d, n, b)
        if i != j and can_take(i) and room(j, d):
            moves.append((score, {i: -1, j: 1}))

    if operator in ("BN-Realloc", "Var-Smooth"):
        for m in s.p.buffer_lines:
            load = util[m] if operator == "BN-Realloc" else s.lines[m]["station_times"]
            worst = load.index(max(load))
            target = max(0, worst - 1)    # the buffer before the critical station
            for a in range(s.k[m]):
                shift("buffers", m, a, m, target, (load[worst] - load[a]) / (max(load) if operator == "Var-Smooth" else 1))
    elif operator == "Flow-Bal":
        for m in s.p.buffer_lines:
            rate = [x[s.at("operators", m, k)] / t for k, t in enumerate(s.lines[m]["station_times"])]
            for k in range(s.k[m] - 1):
                i = s.at("buffers", m, k)
                if room(i, "buffers"):
                    moves.append((abs(math.log(rate[k] / rate[k + 1])), {i: 1}))
    elif operator in ("BN-Shift", "WIP-Bal"):
        for m in s.lines:
            for a in range(s.k[m]):
                for b in range(a + 1 if operator == "WIP-Bal" else 0, s.k[m]):
                    if util[m][b] > util[m][a]:
                        shift("operators", m, a, m, b, util[m][b] - util[m][a])
    elif operator in ("Delay-Prior", "XL-Balance"):
        load = lead if operator == "Delay-Prior" else {m: sum(util[m]) / s.k[m] for m in s.lines}
        top = max(load.values()) or 1.0
        for m in s.lines:
            for n in s.lines:
                if load[n] > load[m]:
                    donors = [a for a in range(s.k[m]) if can_take(s.at("operators", m, a))]
                    takers = [b for b in range(s.k[n]) if room(s.at("operators", n, b), "operators")]
                    if donors and takers:
                        shift("operators", m, min(donors, key=lambda a: util[m][a]), n, max(takers, key=lambda b: util[n][b]),
                              (load[n] - load[m]) / top)
    elif operator == "ROP/ROQ":
        mean, top = sum(lead.values()) / len(lead), max(lead.values()) or 1.0
        for m in s.lines:
            for d in ("rop", "roq"):
                i, score = s.at(d, m), abs(lead[m] - mean) / top
                up = lead[m] > mean       # slow lines need more stock; fast lines can work with less
                if room(i, d):
                    moves.append((score if up else -score, {i: 1}))
                if can_take(i):
                    moves.append((-score if up else score, {i: -1}))
    else:                                 # RLH: life matching first, then longest life, then arrival order
        moves = [(pi, {len(x) - 1: pi - x[-1]}) for pi in range(3) if pi != x[-1]]
    s.rng.shuffle(moves)                  # ties in random order
    moves.sort(key=lambda v: -v[0])
    return [v for _, v in moves[:NEIGHBORHOOD_SIZE]]


def basic_move(s, sol, operator):
    """Operators without domain knowledge, used by VNS."""
    x, rng, lo, hi = list(sol.x), s.rng, s.p.lower_bounds, s.p.upper_bounds
    if operator == "perturbation":
        for i in rng.sample(range(len(x)), 3):
            x[i] = rng.randint(lo[i], hi[i])
    else:
        d = rng.choice(("buffers", "operators", "rop", "roq"))
        i, j = rng.sample([i for v, i in s.index.items() if v[0] == d], 2)
        if operator == "swap":
            x[i], x[j] = x[j], x[i]
        elif x[i] > lo[i] and x[j] < hi[j]:
            x[i], x[j] = x[i] - 1, x[j] + 1
    return x if x != sol.x else None


def granular_move(s, sol, operator, phi):
    """Algorithm 1: choose among the moves whose normalized rank is at most phi. None if no move passes."""
    moves = ranked_moves(s, sol, operator)
    moves = moves[:math.floor(phi * len(moves) + 1e-9)]
    if not moves:
        return None
    x = list(sol.x)
    for i, change in s.rng.choice(moves).items():
        x[i] += change
    return x


# ---------------------------------------------------------------- operator selection
class QAgent:
    """Q-Learning with the previous operator as the state."""

    def __init__(self, operators, rng):
        self.operators, self.rng, self.state = operators, rng, None
        self.q = {(s, a): 0.0 for s in (None, *operators) for a in operators}

    def select(self):
        if self.rng.random() < EPSILON:
            return self.rng.choice(self.operators)
        best = max(self.q[self.state, a] for a in self.operators)
        return self.rng.choice([a for a in self.operators if self.q[self.state, a] == best])

    def learn(self, action, reward):
        future = max(self.q[action, a] for a in self.operators)
        self.q[self.state, action] += ALPHA * (reward + GAMMA * future - self.q[self.state, action])
        self.state = action


class Cycle:
    """Fixed cyclic operator order of the variants without Q-Learning."""

    def __init__(self, operators, rng):
        self.operators, self.i = operators, -1

    def select(self):
        self.i = (self.i + 1) % len(self.operators)
        return self.operators[self.i]

    def learn(self, action, reward):
        pass


def vns(s, variant, random_start=0):
    """Algorithm 2 (KQLG-VNS); the other variants leave out components.

    random_start adds that many randomly generated solutions to the rule-based ones, for cases in which the rules generate a
    limited number of different combinations. This option is an addition to the version described in the paper.
    """
    knowledge, granular, learning, k_max = VARIANTS[variant]
    operators = KNOWLEDGE_OPERATORS if knowledge else BASIC_OPERATORS
    start = seeds(s) if knowledge else [s.p.random(s.rng) for _ in range(ARCHIVE_SIZE)]
    start += [s.p.random(s.rng) for _ in range(random_start)]
    initial = []
    for x in start:
        if s.done():
            break
        initial.append(s.evaluate(x))
    s.store(initial)
    shaking, local = ((QAgent if learning else Cycle)(operators, s.rng) for _ in range(2))
    bounds = [min(v.iat for v in initial), max(v.iat for v in initial), min(v.cost for v in initial), max(v.cost for v in initial)]

    def move(sol, operator):
        if not knowledge:
            return basic_move(s, sol, operator)
        return granular_move(s, sol, operator, PHI_MAX - (PHI_MAX - PHI_MIN) * math.exp(-DECAY * iteration) if granular else 1.0)

    def reward(old, new):
        return (new.iat - old.iat) / ((bounds[1] - bounds[0]) or 1) + (old.cost - new.cost) / ((bounds[3] - bounds[2]) or 1)

    stagnation = iteration = skipped = 0
    restart = False
    while not s.done():
        pool = s.archive or [min(initial, key=lambda v: v.delay)]
        distance = crowding(pool)
        if restart:                       # restart from the sparsest region of the archive
            current, restart = max(pool, key=lambda v: (distance[id(v)], s.rng.random())), False
        else:                             # Choice: binary tournament on the crowding distance
            current = max((s.rng.choice(pool) for _ in range(2)), key=lambda v: distance[id(v)])
        nfe = s.nfe
        action = shaking.select()
        x = move(current, action)
        if x is not None:
            shaken = s.evaluate(x)
            shaking.learn(action, reward(current, shaken))
            current = shaken
        k, improved = 1, True
        while k <= k_max and improved and not s.done():
            action = local.select()
            x = move(current, action)
            if x is not None:
                new = s.evaluate(x)
                local.learn(action, reward(current, new))
                if new.feasible and (dominates(new, current) or not any(dominates(q, new) for q in s.archive)):
                    s.store([new])
                    current, stagnation = new, 0
                    bounds[:] = min(bounds[0], new.iat), max(bounds[1], new.iat), min(bounds[2], new.cost), max(bounds[3], new.cost)
                else:
                    stagnation, improved = stagnation + 1, False
            k += 1
        if stagnation > DELTA_MIN + (DELTA_MAX - DELTA_MIN) * (1 - s.progress()) ** 2:
            restart, stagnation = True, 0
        iteration += 1
        skipped = skipped + 1 if s.nfe == nfe else 0
        if skipped > 10000:               # no operator can change any archive member
            break
    return {"q_local_search": local.q, "q_shaking": shaking.q} if learning else {}


# ---------------------------------------------------------------- baselines
def sort_population(pop):
    """Nondominated sorting with constraint domination, then crowding distance."""
    rest, order = list(pop), []
    while rest:
        front = [a for a in rest if not any(constrained_dominates(b, a) for b in rest)]
        distance = crowding(front)
        order += sorted(front, key=lambda v: -distance[id(v)])
        chosen = {id(v) for v in front}
        rest = [v for v in rest if id(v) not in chosen]
    return order


def clip(s, x):
    return [min(h, max(l, round(v))) for v, l, h in zip(x, s.p.lower_bounds, s.p.upper_bounds)]


def evaluate_all(s, vectors):
    out = []
    for x in vectors:
        if s.done():
            break
        out.append(s.evaluate(x))
    s.store(out)
    return out


def nsga2(s, size=200, elite=60, pc=0.9, pm=0.1):
    pop = sort_population(evaluate_all(s, [s.p.random(s.rng) for _ in range(size)]))
    while not s.done():
        rank, children = {id(v): i for i, v in enumerate(pop)}, []
        for _ in range(size):
            a, b = (min((s.rng.choice(pop) for _ in range(2)), key=lambda v: rank[id(v)]) for _ in range(2))
            x = [s.rng.choice(pair) for pair in zip(a.x, b.x)] if s.rng.random() < pc else list(a.x)
            children.append([s.rng.randint(l, h) if s.rng.random() < pm else v
                             for v, l, h in zip(x, s.p.lower_bounds, s.p.upper_bounds)])
        # Choice: the elite size bounds the parents that survive next to the best children.
        pop = sort_population(pop[:max(elite, size - len(children))] + evaluate_all(s, children))[:size]


def mode(s, size=100, elite=30, factor=0.8, cr=0.8, pm=0.1):
    pop = sort_population(evaluate_all(s, [s.p.random(s.rng) for _ in range(size)]))
    while not s.done():
        trials = []
        for target in pop:
            a, (b, c) = s.rng.choice(pop[:elite]), s.rng.sample(pop, 2)
            x = [u + factor * (v - w) if s.rng.random() < cr else t for t, u, v, w in zip(target.x, a.x, b.x, c.x)]
            trials.append(clip(s, [s.rng.randint(l, h) if s.rng.random() < pm else v
                                   for v, l, h in zip(x, s.p.lower_bounds, s.p.upper_bounds)]))
        pop = sort_population(pop + evaluate_all(s, trials))[:size]


def mopso(s, size=100, w=0.7, c1=1.5, c2=1.5):
    swarm = evaluate_all(s, [s.p.random(s.rng) for _ in range(size)])
    position, best = [list(v.x) for v in swarm], list(swarm)
    velocity = [[0.0] * len(position[0]) for _ in swarm]
    while not s.done():
        for i in range(len(swarm)):
            pool = s.archive or [min(best, key=lambda v: v.delay)]
            distance = crowding(pool)
            leader = max((s.rng.choice(pool) for _ in range(2)), key=lambda v: distance[id(v)])
            velocity[i] = [w * v + c1 * s.rng.random() * (b - x) + c2 * s.rng.random() * (g - x)
                           for v, x, b, g in zip(velocity[i], position[i], best[i].x, leader.x)]
            position[i] = [min(h, max(l, x + v)) for x, v, l, h in zip(position[i], velocity[i], s.p.lower_bounds, s.p.upper_bounds)]
        for i, v in enumerate(evaluate_all(s, [clip(s, x) for x in position])):
            if constrained_dominates(v, best[i]) or (not constrained_dominates(best[i], v) and s.rng.random() < 0.5):
                best[i] = v


BASELINES = {"NSGA-II": nsga2, "MO-DE": mode, "MO-PSO": mopso}


def optimize(algorithm, problem, evaluations=20000, seconds=7200, replications=5, seed=1, random_start=0):
    """Run one algorithm. Returns the nondominated feasible solutions, all evaluated objectives, and the Q-tables."""
    if algorithm not in VARIANTS and algorithm not in BASELINES:
        raise ValueError(f"unknown algorithm {algorithm!r}; use one of {', '.join([*VARIANTS, *BASELINES])}")
    if random_start and not VARIANTS.get(algorithm, (False,))[0]:
        raise ValueError("random_start applies to K-VNS, KG-VNS, and KQLG-VNS; the other algorithms already start randomly")
    if evaluations < 1 or seconds <= 0:
        raise ValueError("evaluations and seconds must be positive")
    s = Search(problem, evaluations, seconds, replications, random.Random(seed))
    extra = (vns(s, algorithm, random_start) if algorithm in VARIANTS else BASELINES[algorithm](s)) or {}
    return {"front": sorted(s.archive, key=lambda v: v.iat), "history": s.history, "evaluations": s.nfe, **extra}
