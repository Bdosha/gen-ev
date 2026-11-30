import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common.ga import tournament
from queens import conflicts, rows_in_conflict


def order_crossover(p1, p2, rng):
    # кусок первого родителя остаётся, остальное добирается из второго без повторов
    n = len(p1)
    a = int(rng.integers(0, n))
    b = int(rng.integers(0, n - 1))
    if b >= a:
        b += 1
    if a > b:
        a, b = b, a
    child = np.full(n, -1, dtype=int)
    child[a : b + 1] = p1[a : b + 1]
    taken = set(int(x) for x in child[a : b + 1])
    pos = (b + 1) % n
    tail = list(p2[b + 1 :]) + list(p2[: b + 1])
    for val in tail:
        val = int(val)
        if val in taken:
            continue
        child[pos] = val
        taken.add(val)
        pos = (pos + 1) % n
    return child


def mutate_swap(p, rng):
    # меняем местами два столбца
    p = np.array(p, dtype=int, copy=True)
    i, j = rng.choice(len(p), size=2, replace=False)
    p[i], p[j] = p[j], p[i]
    return p


def mutate_invert(p, rng):
    # разворачиваем случайный отрезок перестановки
    p = np.array(p, dtype=int, copy=True)
    i, j = sorted(rng.choice(len(p), size=2, replace=False))
    p[i : j + 1] = p[i : j + 1][::-1]
    return p


def repair(p, rng, max_tries, evals_left):
    # пробуем обмен строки, которая уже бьёт по диагонали; оставляем, если атак стало меньше
    used = 0
    if evals_left <= 0:
        return np.array(p, dtype=int, copy=True), None, 0
    p = np.array(p, dtype=int, copy=True)
    fit = conflicts(p)
    used += 1
    tries = 0
    while tries < max_tries and used < evals_left and fit > 0:
        rows = rows_in_conflict(p)
        if not rows:
            break
        i = rows[int(rng.integers(0, len(rows)))]
        j = int(rng.integers(0, len(p) - 1))
        if j >= i:
            j += 1
        trial = p.copy()
        trial[i], trial[j] = trial[j], trial[i]
        trial_fit = conflicts(trial)
        used += 1
        tries += 1
        if trial_fit < fit:
            p = trial
            fit = trial_fit
    return p, fit, used


def run_search(
    n,
    pop_size,
    eval_budget,
    tournament_size,
    crossover_prob,
    mutation,
    repair_tries,
    seed,
):
    rng = np.random.default_rng(seed)
    pop = np.array([rng.permutation(n) for _ in range(pop_size)], dtype=int)
    fit = np.array([conflicts(ind) for ind in pop], dtype=int)
    evals = pop_size

    best_i = int(np.argmin(fit))
    best_p = pop[best_i].copy()
    best_f = int(fit[best_i])
    evals_to_zero = evals if best_f == 0 else None
    history = [(0, evals, best_f)]
    generation = 0

    while evals < eval_budget:
        generation += 1
        children = []
        child_fit = []
        while len(children) < pop_size - 1 and evals < eval_budget:
            p1 = tournament(pop, fit, tournament_size, rng)
            p2 = tournament(pop, fit, tournament_size, rng)
            if rng.random() < crossover_prob:
                child = order_crossover(p1, p2, rng)
            else:
                child = np.array(p1, dtype=int, copy=True)
            if mutation == "swap":
                child = mutate_swap(child, rng)
            else:
                child = mutate_invert(child, rng)
            if repair_tries > 0:
                child, value, used = repair(child, rng, repair_tries, eval_budget - evals)
                evals += used
            else:
                value = conflicts(child)
                evals += 1
            children.append(child)
            child_fit.append(int(value))
            if value < best_f:
                best_f = int(value)
                best_p = child.copy()
            if best_f == 0 and evals_to_zero is None:
                evals_to_zero = evals
            history.append((generation, evals, best_f))

        pop = np.vstack([best_p.reshape(1, -1), np.asarray(children, dtype=int)])
        fit = np.concatenate([[best_f], np.asarray(child_fit, dtype=int)])

    return {
        "best_p": best_p,
        "best_f": best_f,
        "n_evals": evals,
        "evals_to_zero": evals_to_zero,
        "history": history,
    }
