import numpy as np

N = 11

# две расстановки без общих диагоналей, столбцы — перестановка 0..10
OK_A = [7, 3, 1, 9, 5, 0, 2, 10, 8, 6, 4]
OK_B = [1, 6, 4, 10, 0, 9, 5, 2, 8, 3, 7]
# строки и столбцы в порядке, но все ферзи на одной диагонали
BAD_DIAG = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# столбец 0 занят дважды, столбца 1 нет
BAD_COLUMN = [0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def conflicts(p):
    # сколько пар ферзей бьют друг друга по диагонали
    p = np.asarray(p, dtype=int)
    count = 0
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) == abs(int(p[i]) - int(p[j])):
                count += 1
    return count


def is_permutation(p, n=N):
    p = [int(x) for x in p]
    return len(p) == n and sorted(p) == list(range(n))


def rows_in_conflict(p):
    # номера строк, у которых есть хотя бы одна диагональная атака
    p = np.asarray(p, dtype=int)
    bad = set()
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) == abs(int(p[i]) - int(p[j])):
                bad.add(i)
                bad.add(j)
    return sorted(bad)


def board_text(p):
    # Q — ферзь, точка — пустая клетка. Строка i, столбец p[i]
    p = [int(x) for x in p]
    n = len(p)
    lines = []
    for i in range(n):
        row = ["."] * n
        if 0 <= p[i] < n:
            row[p[i]] = "Q"
        lines.append(" ".join(row))
    return "\n".join(lines)
