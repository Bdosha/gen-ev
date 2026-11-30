import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
HISTORY_CSV = RESULTS / "history.csv"
BUDGET = 2000

LABELS = {
    "penalty_swap": "штраф, обмен",
    "repair_swap": "ремонт, обмен",
    "penalty_invert": "штраф, инверсия",
    "random": "случайные перестановки",
}


def read_history():
    with HISTORY_CSV.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def series_by_generation(rows, config):
    # в файле несколько строк на одно поколение, для графика берём конец поколения
    last = {}
    for row in rows:
        if row["config"] != config or row["generation"] == "":
            continue
        key = (int(row["seed"]), int(row["generation"]))
        n_evals = int(row["n_evals"])
        prev = last.get(key)
        if prev is None or n_evals >= prev[0]:
            last[key] = (n_evals, float(row["best_f"]))
    buckets = {}
    for (_, gen), (_, value) in last.items():
        buckets.setdefault(gen, []).append(value)
    gens = sorted(buckets)
    mins, means, maxs = [], [], []
    for gen in gens:
        values = np.array(buckets[gen], dtype=float)
        mins.append(values.min())
        means.append(values.mean())
        maxs.append(values.max())
    return np.array(gens), np.array(mins), np.array(means), np.array(maxs)


def step_curve(points, budget):
    # points: пары (число подсчётов, лучшее значение), по возрастанию
    ys = np.full(budget, np.nan)
    current = float(points[0][1])
    j = 0
    for e in range(int(points[0][0]), budget + 1):
        while j + 1 < len(points) and points[j + 1][0] <= e:
            j += 1
            current = float(points[j][1])
        ys[e - 1] = current
    return ys


def mean_by_evals(rows, config, budget):
    by_seed = {}
    for row in rows:
        if row["config"] != config:
            continue
        by_seed.setdefault(int(row["seed"]), []).append(
            (int(row["n_evals"]), float(row["best_f"]))
        )
    curves = []
    for seed in sorted(by_seed):
        points = sorted(by_seed[seed], key=lambda item: item[0])
        curves.append(step_curve(points, budget))
    stacked = np.vstack(curves)
    count = np.sum(~np.isnan(stacked), axis=0)
    total = np.nansum(stacked, axis=0)
    means = np.full(budget, np.nan)
    np.divide(total, count, out=means, where=count > 0)
    return np.arange(1, budget + 1), means


def plot_generations(rows, out_path):
    gens, mins, means, maxs = series_by_generation(rows, "penalty_swap")
    plt.figure(figsize=(8, 4.5))
    plt.plot(gens, mins, label="минимум по запускам")
    plt.plot(gens, means, label="среднее по запускам")
    plt.plot(gens, maxs, label="максимум по запускам")
    plt.xlabel("поколение")
    plt.ylabel("лучшее число конфликтов")
    plt.title("Штраф и обмен, 20 запусков")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print("saved", out_path)


def plot_compare(rows, out_path):
    plt.figure(figsize=(8, 4.5))
    for config in ("penalty_swap", "repair_swap", "penalty_invert", "random"):
        xs, means = mean_by_evals(rows, config, BUDGET)
        # линия и так плотная, рисуем каждый 10-й отсчёт, чтобы файл не раздувался
        plt.plot(xs[::10], means[::10], label=LABELS[config])
    plt.xlabel("число подсчётов конфликтов")
    plt.ylabel("среднее лучшее число конфликтов")
    plt.title("Четыре серии, 20 запусков")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print("saved", out_path)


def main():
    if not HISTORY_CSV.exists():
        print("нет файла", HISTORY_CSV, file=sys.stderr)
        print("сначала: python lab02/run.py --all", file=sys.stderr)
        raise SystemExit(1)
    rows = read_history()
    plot_generations(rows, RESULTS / "ga_penalty_swap.png")
    plot_compare(rows, RESULTS / "compare.png")


if __name__ == "__main__":
    main()
