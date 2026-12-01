"""Вариант 1: меметический ГА (SBX) + Нелдер — Мид

Автор: Прудий Ярослав Романович, K3342
"""
from __future__ import annotations

import operator

import numpy as np


DEFAULTS = dict(
    pop_size=40,
    local_share=0.2,
    tournament_size=3,
    elite_size=2,
    crossover_prob=0.9,
    sbx_eta=2.0,
    mutation_prob=0.5,       
    mutation_scale=0.06,    
    reset_prob=0.04,     
    immigrants=3,       
    local_interval=5,
    local_max_nfe=200,
    simplex_step=0.05,
    x_tol=1e-8,            
    f_tol=1e-12,
)


class Budget:

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self._fallback_x, self._fallback_f = None, np.inf
        self._fallback_key = (np.inf, np.inf)

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        violation = 0.0
        for g in self.constraints:
            value = float(g(x))
            if not np.isfinite(value):
                return np.inf
            violation += max(0.0, value)
        return violation

    def eval(self, x) -> float:
        if not self.left:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        if not np.isfinite(fx):
            fx = np.inf
        violation = self.violation(x)
        if self._fallback_x is None or (violation, fx) < self._fallback_key:
            self._fallback_key = (violation, fx)
            self._fallback_x, self._fallback_f = x.copy(), fx
        if violation == 0.0 and fx < self.best_f:
            self.best_x, self.best_f = x.copy(), fx
        self.history.append(self.best_f)
        return fx + self.penalty * violation

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        feasible = self.best_x is not None
        x = self.best_x if feasible else self._fallback_x
        fx = self.best_f if feasible else self._fallback_f
        return dict(x=x.copy(), f=float(fx), nfe=self.nfe,
                    history=self.history, switches=self.switches,
                    snapshots=self.snapshots, feasible=feasible)


def _eval_unit(B, u):
    return B.eval(B.lo + np.clip(u, 0.0, 1.0) * (B.hi - B.lo))


def _initial_population(rng, size):
    pop = np.empty((size, 2))
    for j in range(2):
        pop[:, j] = (rng.permutation(size) + rng.random(size)) / size
    return pop


def _tournament(pop, values, rng, size):
    candidates = rng.integers(len(pop), size=size)
    return pop[candidates[np.argmin(values[candidates])]]


def _sbx(a, b, rng, eta, probability):
    if rng.random() >= probability:
        return a.copy(), b.copy()
    u = rng.random(2)
    power = 1.0 / (eta + 1.0)
    beta = np.where(u <= 0.5, (2.0 * u) ** power,
                    (1.0 / (2.0 * np.maximum(1.0 - u, 1e-15))) ** power)
    middle = (a + b) / 2.0
    offset = beta * (a - b) / 2.0
    first, second = middle + offset, middle - offset
    swap = rng.random(2) < 0.5
    return (np.clip(np.where(swap, second, first), 0.0, 1.0),
            np.clip(np.where(swap, first, second), 0.0, 1.0))


def _mutate(x, rng, p):
    mask = rng.random(2) < p["mutation_prob"]
    x = x + mask * rng.normal(0.0, p["mutation_scale"], size=2)
    reset = rng.random(2) < p["reset_prob"]
    x = np.where(reset, rng.random(2), x)
    return np.clip(x, 0.0, 1.0)


def _generation(B, rng, pop, values, quota, p):
    order = np.argsort(values, kind="stable")
    elite = min(p["elite_size"], len(pop) - 1)
    next_pop = [x.copy() for x in pop[order[:elite]]]
    next_values = list(values[order[:elite]])
    end = B.nfe + min(quota, B.left)
    immigrants = min(p["immigrants"], len(pop) - elite)
    offspring_target = len(pop) - immigrants

    while len(next_pop) < len(pop) and B.nfe < end:
        if len(next_pop) >= offspring_target:
            children = (rng.random(2),)
        else:
            a = _tournament(pop, values, rng, p["tournament_size"])
            b = _tournament(pop, values, rng, p["tournament_size"])
            children = _sbx(a, b, rng, p["sbx_eta"], p["crossover_prob"])
            children = tuple(_mutate(x, rng, p) for x in children)

        for child in children:
            if len(next_pop) >= len(pop) or B.nfe >= end:
                break
            if len(children) == 2 and len(next_pop) >= offspring_target:
                break
            next_pop.append(child)
            next_values.append(_eval_unit(B, child))

    for i in order:
        if len(next_pop) == len(pop):
            break
        next_pop.append(pop[i].copy())
        next_values.append(values[i])
    return np.array(next_pop), np.array(next_values)


def local_stage(B: Budget, rng, budget, x0=None, f0=None, **p):
    p = {**DEFAULTS, **p}
    end = B.nfe + min(int(budget), B.left)
    if x0 is None:
        x0 = rng.random(2)

    simplex = np.tile(np.clip(x0, 0.0, 1.0), (3, 1))
    for j in range(2):
        step = p["simplex_step"]
        simplex[j + 1, j] += step if simplex[0, j] <= 1.0 - step else -step
    simplex = np.clip(simplex, 0.0, 1.0)
    values = np.full(3, np.inf)

    def evaluate(u):
        if B.nfe >= end:
            return np.inf
        return _eval_unit(B, u)

    values[0] = evaluate(simplex[0]) if f0 is None else float(f0)
    for i in (1, 2):
        values[i] = evaluate(simplex[i])

    while B.nfe < end:
        order = np.argsort(values, kind="stable")
        simplex, values = simplex[order], values[order]
        spread = np.max(np.abs(simplex[1:] - simplex[0]))
        finite = np.all(np.isfinite(values))
        if finite and spread <= p["x_tol"] and (
                np.max(np.abs(values[1:] - values[0]))
                <= p["f_tol"] * max(1.0, abs(values[0]))):
            break

        center = (simplex[0] + simplex[1]) / 2.0
        reflected = np.clip(2.0 * center - simplex[2], 0.0, 1.0)
        fr = evaluate(reflected)

        if fr < values[0]:
            expanded = np.clip(center + 2.0 * (reflected - center), 0.0, 1.0)
            fe = evaluate(expanded)
            simplex[2], values[2] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[1]:
            simplex[2], values[2] = reflected, fr
        else:
            outside = fr < values[2]
            target = reflected if outside else simplex[2]
            contracted = np.clip(center + 0.5 * (target - center), 0.0, 1.0)
            fc = evaluate(contracted)
            threshold = fr if outside else values[2]
            if np.isfinite(fc) and (fc <= threshold if outside else fc < threshold):
                simplex[2], values[2] = contracted, fc
            else:
                for i in (1, 2):
                    if B.nfe >= end:
                        break
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    values[i] = evaluate(simplex[i])

    best = int(np.argmin(values))
    return simplex[best].copy(), float(values[best])


def global_stage(B: Budget, rng, budget, pop_size, local_budget=0, **p):
    p = {**DEFAULTS, **p, "pop_size": pop_size}
    global_limit = min(int(budget), B.left)
    local_limit = min(int(local_budget), B.left - global_limit)
    global_used = local_used = generation = 0
    pop = np.empty((0, 2))
    values = np.empty(0)
    refined = []
    snapshot_taken = False
    mid_taken = False

    def snapshot(name):
        B.snap(name, B.lo + pop * (B.hi - B.lo))

    def refine(quota, final=False):
        nonlocal local_used, snapshot_taken

        choice = None
        for i in np.argsort(values, kind="stable"):
            if all(np.linalg.norm(pop[i] - old) > 0.03 for old in refined):
                choice = int(i)
                break

        if final and len(pop):
            choice = int(np.argmin(values))

        start = pop[choice].copy() if choice is not None else rng.random(2)
        cached = values[choice] if choice is not None else None
        B.stage("Нелдер — Мид")
        before = B.nfe
        x, value = local_stage(B, rng, quota, x0=start, f0=cached, **p)
        local_used += B.nfe - before
        refined.append(x.copy())

        if len(pop):
            replace = choice if choice is not None else int(np.argmax(values))
            if value < values[replace]:
                pop[replace], values[replace] = x, value
            if not snapshot_taken:
                snapshot("после первого уточнения")
                snapshot_taken = True

    if global_limit:
        B.stage("ГА")
        size = min(pop_size, global_limit)
        pop = _initial_population(rng, size)
        values = np.array([_eval_unit(B, x) for x in pop])
        global_used += size
        snapshot("начальная популяция")

        while global_used < global_limit and B.left:
            before = B.nfe
            pop, values = _generation(B, rng, pop, values,
                                      global_limit - global_used, p)
            global_used += B.nfe - before
            generation += 1

            if not mid_taken and global_used >= global_limit / 2:
                snapshot("середина поиска ГА")
                mid_taken = True

            available = min(int(local_limit * global_used / global_limit) - local_used,
                            local_limit - local_used - p["local_max_nfe"])
            if (generation % p["local_interval"] == 0
                    and available >= p["local_max_nfe"]):
                refine(p["local_max_nfe"])
                B.stage("ГА")

    first = True
    while local_used < local_limit and B.left:
        quota = min(p["local_max_nfe"], local_limit - local_used, B.left)
        before = B.nfe
        refine(quota, final=first)
        first = False
        if B.nfe == before:
            break

    if len(pop):
        snapshot("конечная популяция")
    elif B.best_x is not None:
        B.snap("локальное решение", [B.best_x])


def _validate(bounds, max_nfe, p):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("bounds должен содержать две пары конечных чисел")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Нижняя граница должна быть меньше верхней")

    max_nfe = operator.index(max_nfe)
    if max_nfe < 1:
        raise ValueError("max_nfe должен быть положительным целым числом")

    for name in ("pop_size", "tournament_size", "elite_size", "immigrants",
                 "local_interval", "local_max_nfe"):
        p[name] = operator.index(p[name])

    if p["pop_size"] < 2 or p["tournament_size"] < 1 or p["elite_size"] < 1:
        raise ValueError("Некорректный размер популяции, турнира или элиты")
    if p["elite_size"] >= p["pop_size"] or p["immigrants"] < 0:
        raise ValueError("Элита должна быть меньше популяции; immigrants >= 0")
    if p["local_interval"] < 1 or p["local_max_nfe"] < 3:
        raise ValueError("local_interval >= 1, local_max_nfe >= 3")

    for name in ("local_share", "crossover_prob", "mutation_prob", "reset_prob"):
        if not np.isfinite(p[name]) or not 0 <= p[name] <= 1:
            raise ValueError(name + " должен лежать в [0, 1]")

    for name in ("sbx_eta", "mutation_scale", "simplex_step", "x_tol", "f_tol"):
        if not np.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(name + " должен быть положительным конечным числом")

    if p["simplex_step"] > 1:
        raise ValueError("simplex_step не должен превышать 1")

    return bounds, max_nfe


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Вернуть dict(x, f, nfe, history, switches, snapshots, feasible).

    local_share=0: только ГА; 0.2: гибрид; 0.95: преимущественно NM.
    При отсутствии допустимых точек feasible=False; возвращается вычисленная
    точка с наименьшим нарушением ограничений, а не гарантированный минимум.
    """
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError("Неизвестные параметры: " + ", ".join(sorted(unknown)))

    p = {**DEFAULTS, **params}
    bounds, max_nfe = _validate(bounds, max_nfe, p)
    B = Budget(f, bounds, max_nfe, constraints)
    rng = np.random.default_rng(seed)
    local_budget = int(max_nfe * p["local_share"])
    global_stage(B, rng, max_nfe - local_budget,
                 local_budget=local_budget, **p)
    return B.result()