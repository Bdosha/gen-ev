import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from ga import run_search
from queens import conflicts

RESULTS = HERE / "results"
RUNS_CSV = RESULTS / "runs.csv"
HISTORY_CSV = RESULTS / "history.csv"

RUN_FIELDS = [
    "config",
    "seed",
    "best_f",
    "solved",
    "evals_to_zero",
    "n_evals",
    "seconds",
    "permutation",
]
HIST_FIELDS = ["config", "seed", "generation", "n_evals", "best_f"]

# штраф или ремонт; мутация обменом или инверсией
SERIES = {
    "penalty_swap": {"mutation": "swap", "repair": False},
    "repair_swap": {"mutation": "swap", "repair": True},
    "penalty_invert": {"mutation": "invert", "repair": False},
}


def load_config():
    with (HERE / "config.json").open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def replace_config_rows(path, fieldnames, config_name, new_rows):
    old = [row for row in read_csv(path) if row["config"] != config_name]
    write_csv(path, fieldnames, old + new_rows)


def format_p(p):
    return " ".join(str(int(v)) for v in p)


def blank_zero(value):
    if value is None:
        return ""
    return str(int(value))


def run_ga_series(cfg, name, spec):
    repair_tries = int(cfg["repair_tries"]) if spec["repair"] else 0
    run_rows = []
    hist_rows = []
    for seed in cfg["seeds"]:
        t0 = time.perf_counter()
        result = run_search(
            n=int(cfg["n"]),
            pop_size=int(cfg["pop_size"]),
            eval_budget=int(cfg["eval_budget"]),
            tournament_size=int(cfg["tournament_size"]),
            crossover_prob=float(cfg["crossover_prob"]),
            mutation=spec["mutation"],
            repair_tries=repair_tries,
            seed=int(seed),
        )
        seconds = time.perf_counter() - t0
        solved = int(result["best_f"] == 0)
        run_rows.append(
            {
                "config": name,
                "seed": seed,
                "best_f": result["best_f"],
                "solved": solved,
                "evals_to_zero": blank_zero(result["evals_to_zero"]),
                "n_evals": result["n_evals"],
                "seconds": f"{seconds:.4f}",
                "permutation": format_p(result["best_p"]),
            }
        )
        for generation, n_evals, best_f in result["history"]:
            hist_rows.append(
                {
                    "config": name,
                    "seed": seed,
                    "generation": generation,
                    "n_evals": n_evals,
                    "best_f": best_f,
                }
            )
        print(
            f"{name} seed={seed} best={result['best_f']} "
            f"solved={solved} zero_at={result['evals_to_zero']} time={seconds:.3f}s"
        )
    return run_rows, hist_rows


def random_search(cfg):
    n = int(cfg["n"])
    budget = int(cfg["eval_budget"])
    run_rows = []
    hist_rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(int(seed))
        t0 = time.perf_counter()
        best_f = None
        best_p = None
        evals_to_zero = None
        for n_eval in range(1, budget + 1):
            p = rng.permutation(n)
            value = conflicts(p)
            if best_f is None or value < best_f:
                best_f = value
                best_p = p.copy()
            if best_f == 0 and evals_to_zero is None:
                evals_to_zero = n_eval
            if n_eval == 1 or n_eval % 20 == 0 or n_eval == budget:
                hist_rows.append(
                    {
                        "config": "random",
                        "seed": seed,
                        "generation": "",
                        "n_evals": n_eval,
                        "best_f": best_f,
                    }
                )
        seconds = time.perf_counter() - t0
        run_rows.append(
            {
                "config": "random",
                "seed": seed,
                "best_f": best_f,
                "solved": int(best_f == 0),
                "evals_to_zero": blank_zero(evals_to_zero),
                "n_evals": budget,
                "seconds": f"{seconds:.4f}",
                "permutation": format_p(best_p),
            }
        )
        print(
            f"random seed={seed} best={best_f} zero_at={evals_to_zero} time={seconds:.3f}s"
        )
    return run_rows, hist_rows


def main():
    parser = argparse.ArgumentParser(description="Серия запусков для лабораторной 2")
    parser.add_argument("--all", action="store_true", help="Все четыре серии")
    parser.add_argument(
        "--series",
        choices=list(SERIES) + ["random"],
        help="Одна серия: penalty_swap, repair_swap, penalty_invert или random",
    )
    args = parser.parse_args()
    cfg = load_config()
    names = list(SERIES) + ["random"] if args.all else [args.series]
    if not names or names == [None]:
        parser.error("нужен --all или --series")

    for name in names:
        if name == "random":
            runs, hist = random_search(cfg)
        else:
            runs, hist = run_ga_series(cfg, name, SERIES[name])
        replace_config_rows(RUNS_CSV, RUN_FIELDS, name, runs)
        replace_config_rows(HISTORY_CSV, HIST_FIELDS, name, hist)


if __name__ == "__main__":
    main()
