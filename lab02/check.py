import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from ga import order_crossover, run_search
from queens import BAD_COLUMN, BAD_DIAG, OK_A, OK_B, conflicts, is_permutation


def main():
    if conflicts(OK_A) != 0 or conflicts(OK_B) != 0:
        raise SystemExit("у заготовленных досок есть атаки")
    if not is_permutation(OK_A) or not is_permutation(OK_B):
        raise SystemExit("допустимый пример не перестановка")
    if conflicts(BAD_DIAG) == 0:
        raise SystemExit("диагональный пример почему-то без атак")
    if is_permutation(BAD_COLUMN):
        raise SystemExit("пример с повтором столбца оказался перестановкой")

    rng = np.random.default_rng(1)
    for _ in range(30):
        p1 = rng.permutation(11)
        p2 = rng.permutation(11)
        child = order_crossover(p1, p2, rng)
        if not is_permutation(child):
            raise SystemExit(f"OX сломал перестановку: {child}")

    kwargs = dict(
        n=11,
        pop_size=20,
        eval_budget=100,
        tournament_size=3,
        crossover_prob=0.9,
        mutation="swap",
        repair_tries=0,
    )
    a = run_search(seed=1, **kwargs)
    b = run_search(seed=1, **kwargs)
    if a["n_evals"] != 100 or a["best_f"] != b["best_f"] or not np.array_equal(a["best_p"], b["best_p"]):
        raise SystemExit("два запуска с одним seed дали разный ответ")
    print("check ok", a["best_f"])


if __name__ == "__main__":
    main()
