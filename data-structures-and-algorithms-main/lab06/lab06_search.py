#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 6. Линейный, бинарный и интерполяционный поиск: сравнение.

Студент: Данилов Всеволод Александрович
Группа:  БВТ2503
Вариант: 8 (seed = 30 + 8 = 38)

Каждая функция поиска работает с отсортированным по неубыванию массивом
и возвращает пару (индекс найденного элемента или -1, число сравнений ключей).

Запуск:
    python lab06_search.py --variant 8
"""
from __future__ import annotations

import argparse
import bisect
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска (реализуются вручную, без in/index/bisect)
# ---------------------------------------------------------------------------


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Возвращает (индекс первого вхождения или -1, число сравнений ключей).
    Сложность: O(n) в среднем и худшем случаях, O(1) в лучшем (a[0] == key).
    Дополнительная память: O(1).
    """
    cmp_count = 0
    for i, val in enumerate(a):
        cmp_count += 1
        if val == key:
            return i, cmp_count
    return -1, cmp_count


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном по неубыванию массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Инвариант цикла: если key присутствует в массиве, он гарантированно
    принадлежит отрезку [lo, hi]. При каждой итерации длина отрезка строго
    уменьшается не менее чем вдвое, что гарантирует завершение цикла.
    Сложность: O(log n) в среднем и худшем случаях, O(1) в лучшем.
    Дополнительная память: O(1).
    """
    lo = 0
    hi = len(a) - 1
    cmp_count = 0

    while lo <= hi:
        mid = lo + (hi - lo) // 2
        cmp_count += 1
        if a[mid] == key:
            return mid, cmp_count
        cmp_count += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1

    return -1, cmp_count


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном по неубыванию массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Позиция зонда: mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo]).
    Инвариант цикла: если key присутствует в массиве, он лежит в [lo, hi].
    Защита:
    - проверка a[lo] <= key <= a[hi] предотвращает выход mid за границы [lo, hi];
    - при lo == hi или a[lo] == a[hi] исключается деление на ноль.
    Сложность:
    - O(log log n) в среднем на равномерно распределённых данных;
    - O(n) в худшем случае на сильно неравномерных (экспоненциальных) данных.
    Дополнительная память: O(1).
    """
    if not a:
        return -1, 0

    lo = 0
    hi = len(a) - 1
    cmp_count = 0

    while lo <= hi:
        cmp_count += 1
        if key < a[lo]:
            break
        cmp_count += 1
        if key > a[hi]:
            break

        if lo == hi:
            cmp_count += 1
            return (lo, cmp_count) if a[lo] == key else (-1, cmp_count)

        # Защита от деления на ноль при равных крайних элементах на отрезке [lo, hi]
        cmp_count += 1
        if a[lo] == a[hi]:
            cmp_count += 1
            return (lo, cmp_count) if a[lo] == key else (-1, cmp_count)

        mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        cmp_count += 1
        if a[mid] == key:
            return mid, cmp_count

        cmp_count += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1

    return -1, cmp_count


# ---------------------------------------------------------------------------
# 2. Данные по варианту: два распределения, присутствующие/отсутствующие ключи
# ---------------------------------------------------------------------------


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей:
    - 'uniform': равномерное распределение на [0, 10*n];
    - 'exponential': неравномерное (экспоненциальное, значения сгущаются у нуля).
    """
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(
    a: list[int],
    rng: random.Random,
    count: int,
    present: bool,
) -> list[int]:
    """Подбор count ключей: присутствующие берутся из массива,
    отсутствующие выбираются вне множества его значений.
    """
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    hi = (a[-1] if a else 0) + 2
    keys: list[int] = []
    while len(keys) < count:
        k = rng.randint(-hi, hi)
        if k not in have:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# 3. Верификация: граничные случаи, инварианты, сверка с эталоном stdlib
#    (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------

ALGORITHMS: list[tuple[str, Callable[[list[int], int], tuple[int, int]]]] = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


def self_check() -> None:
    """Граничные случаи, вырожденные массивы и сверка с эталоном stdlib."""
    print("Запуск self_check (граничные случаи и сверка с in/index/bisect)...")

    for name, fn in ALGORITHMS:
        # Пустой массив: элемент не найден, сравнений нет.
        assert fn([], 1) == (-1, 0), f"{name}: пустой массив"

        # Один элемент: найден / не найден (меньше и больше элемента).
        assert fn([7], 7)[0] == 0, f"{name}: один элемент, ключ найден"
        assert fn([7], 3) == (-1, fn([7], 3)[1]) and fn([7], 3)[1] >= 1, (
            f"{name}: один элемент, ключ меньше"
        )
        assert fn([7], 10)[0] == -1 and fn([7], 10)[1] >= 1, (
            f"{name}: один элемент, ключ больше"
        )

        # Вырожденный массив из одинаковых элементов (проверка защиты от a[hi] == a[lo]).
        eq = [5, 5, 5, 5, 5]
        idx_eq, cmp_eq = fn(eq, 5)
        assert idx_eq != -1 and eq[idx_eq] == 5 and cmp_eq >= 1, (
            f"{name}: массив одинаковых элементов, ключ найден"
        )
        assert fn(eq, 4)[0] == -1, f"{name}: массив одинаковых, ключ меньше"
        assert fn(eq, 6)[0] == -1, f"{name}: массив одинаковых, ключ больше"

        # Первый, последний, дубликаты и отсутствующие ключи (внутри и вне диапазона).
        a = [1, 3, 3, 5, 8, 13, 21]
        assert fn(a, 1)[0] == 0, f"{name}: первый элемент"
        assert fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент"
        idx_dup, _ = fn(a, 3)
        assert idx_dup in (1, 2), f"{name}: дубликат ключа 3"
        assert fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона"
        assert fn(a, -5)[0] == -1, f"{name}: ключ левее диапазона"
        assert fn(a, 100)[0] == -1, f"{name}: ключ правее диапазона"

    # Массивы с отрицательными ключами и сверка с эталоном stdlib на 400 тестах.
    rng = random.Random(0)
    for trial in range(400):
        if trial < 50:
            # Вырожденные массивы с частыми повторами (проверка защиты интерполяции)
            val = rng.randint(-10, 10)
            a = [val] * rng.randint(1, 20)
        else:
            a = sorted(rng.randint(-30, 60) for _ in range(rng.randint(1, 50)))
        key = rng.randint(-35, 65)

        # Эталон присутствия ключа — bisect_left (и эквивалентно оператор in).
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        assert present == (key in a)

        for name, fn in ALGORITHMS:
            idx, cmp_count = fn(a, key)
            assert cmp_count >= 1, f"{name}: счётчик сравнений не ведётся"
            if present:
                assert 0 <= idx < len(a) and a[idx] == key, (
                    f"{name}: ключ {key} не найден в {a}"
                )
            else:
                assert idx == -1, f"{name}: найден отсутствующий ключ {key}"

        # Линейный поиск обязан возвращать индекс первого вхождения — эталон list.index.
        if present:
            assert linear_search(a, key)[0] == a.index(key)

    print("self_check: OK (все тесты успешно пройдены)")


# ---------------------------------------------------------------------------
# 4. Бенчмарк: сравнения и время от n (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5      # число повторов серии замеров (берётся медиана)
N_KEYS = 200     # число ключей в одной серии поисков


def bench(fn: Callable[[list[int], int], tuple[int, int]],
          a: list[int], keys: list[int]) -> float:
    """Медиана времени одной серии поисков по REPEATS запускам с прогревом."""
    for k in keys:  # прогрев — не учитывается
        fn(a, k)
    times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for k in keys:
            fn(a, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn: Callable[[list[int], int], tuple[int, int]],
                     a: list[int], keys: list[int]) -> float:
    """Среднее число сравнений ключей на один поиск."""
    return statistics.mean(fn(a, k)[1] for k in keys)


def compute_slope(xs: list[float], ys: list[float]) -> float:
    """Наклон прямой в log-log координатах: log(y) = k * log(x) + b."""
    log_x = np.log(xs)
    log_y = np.log(ys)
    k, _ = np.polyfit(log_x, log_y, 1)
    return float(k)


def plot_results(
    results: dict[str, dict[bool, dict[str, list[tuple[int, float, float]]]]],
    variant: int,
) -> Path:
    """Построение графиков «сравнения от n», «время от n» для обоих распределений,
    линейного анализа зависимости от log2(n) и сводной карточки варианта.
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))

    colors = {
        "linear": "#d62728",
        "binary": "#1f77b4",
        "interpolation": "#2ca02c",
    }
    algo_labels = {
        "linear": "Линейный поиск O(n)",
        "binary": "Бинарный поиск O(log n)",
        "interpolation": "Интерполяционный поиск",
    }
    present_styles = {
        True: ("-", "o", "ключ есть"),
        False: ("--", "s", "ключа нет"),
    }

    dist_configs = [
        ("uniform", "Равномерное распределение (uniform)", 0),
        ("exponential", "Экспоненциальное распределение (exponential)", 1),
    ]

    for dist, dist_title, row in dist_configs:
        ax_cmp = axes[row, 0]
        ax_time = axes[row, 1]

        for name, _ in ALGORITHMS:
            for present in (True, False):
                pts = results[dist][present][name]
                xs = [p[0] for p in pts]
                cmps = [p[1] for p in pts]
                ts = [p[2] for p in pts]
                ls, marker, key_lbl = present_styles[present]
                label = f"{algo_labels[name]} ({key_lbl})"

                ax_cmp.plot(
                    xs, cmps, linestyle=ls, marker=marker,
                    color=colors[name], linewidth=1.8, markersize=5,
                    alpha=0.95 if present else 0.72, label=label,
                )
                ax_time.plot(
                    xs, ts, linestyle=ls, marker=marker,
                    color=colors[name], linewidth=1.8, markersize=5,
                    alpha=0.95 if present else 0.72, label=label,
                )

        # Линейная аппроксимация наклона в log-log для присутствующих ключей
        lin_pts = results[dist][True]["linear"]
        slope_lin_cmp = compute_slope([p[0] for p in lin_pts], [p[1] for p in lin_pts])
        slope_lin_t = compute_slope([p[0] for p in lin_pts], [p[2] for p in lin_pts])

        ax_cmp.set_xscale("log")
        ax_cmp.set_yscale("log")
        ax_cmp.set_xlabel("Размер массива n (log)", fontsize=10)
        ax_cmp.set_ylabel("Среднее число сравнений (log)", fontsize=10)
        ax_cmp.set_title(
            f"{dist_title}\nСреднее число сравнений от n (наклон linear k={slope_lin_cmp:.2f})",
            fontsize=11, fontweight="bold",
        )
        ax_cmp.grid(True, which="both", alpha=0.3)
        ax_cmp.legend(fontsize=7.8, loc="upper left")

        ax_time.set_xscale("log")
        ax_time.set_yscale("log")
        ax_time.set_xlabel("Размер массива n (log)", fontsize=10)
        ax_time.set_ylabel(f"Время {N_KEYS} поисков, с (log)", fontsize=10)
        ax_time.set_title(
            f"{dist_title}\nВремя серии поисков от n (наклон linear k={slope_lin_t:.2f})",
            fontsize=11, fontweight="bold",
        )
        ax_time.grid(True, which="both", alpha=0.3)
        ax_time.legend(fontsize=7.8, loc="upper left")

    # Панель (2, 0): линейные оси от log2(n) для сублинейных алгоритмов (присутствующие ключи)
    ax_log = axes[2, 0]
    log2_sizes = [math.log2(n) for n in SIZES]

    bin_u_cmp = [p[1] for p in results["uniform"][True]["binary"]]
    int_u_cmp = [p[1] for p in results["uniform"][True]["interpolation"]]
    bin_e_cmp = [p[1] for p in results["exponential"][True]["binary"]]
    int_e_cmp = [p[1] for p in results["exponential"][True]["interpolation"]]

    ax_log.plot(
        log2_sizes, bin_u_cmp, "o-", color="#1f77b4", linewidth=2,
        label="Binary (uniform): линейный рост от log₂ n",
    )
    ax_log.plot(
        log2_sizes, int_u_cmp, "o-", color="#2ca02c", linewidth=2,
        label="Interpolation (uniform): пологая кривая O(log log n)",
    )
    ax_log.plot(
        log2_sizes, bin_e_cmp, "s--", color="#ff7f0e", linewidth=1.8,
        label="Binary (exponential): стабильный O(log n)",
    )
    ax_log.set_xlabel("log₂(n)", fontsize=10)
    ax_log.set_ylabel("Среднее число сравнений (линейная шкала)", fontsize=10)
    ax_log.set_title(
        "Сравнение O(log n) и O(log log n) в координатах от log₂(n)\n"
        f"(на exponential interpolation деградирует до {int_e_cmp[-1]:.1f} сравн. при n=10⁵)",
        fontsize=10.5, fontweight="bold",
    )
    ax_log.grid(True, alpha=0.3)
    ax_log.legend(fontsize=8.5, loc="upper left")

    # Панель (2, 1): сводная карточка Варианта 8
    ax_sum = axes[2, 1]
    ax_sum.axis("off")

    u_bin_100k = results["uniform"][True]["binary"][-1]
    u_int_100k = results["uniform"][True]["interpolation"][-1]
    e_bin_100k = results["exponential"][True]["binary"][-1]
    e_int_100k = results["exponential"][True]["interpolation"][-1]
    u_lin_100k = results["uniform"][True]["linear"][-1]

    summary_text = (
        f"ЛАБОРАТОРНАЯ РАБОТА № 6\n"
        f"Линейный, бинарный и интерполяционный поиск\n"
        f"{'=' * 48}\n"
        f"• Студент: Данилов Всеволод Александрович\n"
        f"• Группа:  БВТ2503\n"
        f"• Вариант: {variant} (seed = {30 + variant})\n"
        f"• Ключей в серии: {N_KEYS}, повторов: {REPEATS} (медиана)\n"
        f"{'-' * 48}\n"
        f"Результаты при n = 100 000 (ключ присутствует):\n"
        f"1. Равномерное распределение (uniform):\n"
        f"   • linear:        {u_lin_100k[1]:8.1f} сравн., {u_lin_100k[2]:.6f} с\n"
        f"   • binary:        {u_bin_100k[1]:8.1f} сравн., {u_bin_100k[2]:.6f} с\n"
        f"   • interpolation: {u_int_100k[1]:8.1f} сравн., {u_int_100k[2]:.6f} с\n"
        f"   -> Интерполяция выигрывает по сравнениям\n"
        f"      в {u_bin_100k[1] / u_int_100k[1]:.2f}x раз (O(log log n) vs O(log n))\n\n"
        f"2. Неравномерное распределение (exponential):\n"
        f"   • binary:        {e_bin_100k[1]:8.1f} сравн., {e_bin_100k[2]:.6f} с\n"
        f"   • interpolation: {e_int_100k[1]:8.1f} сравн., {e_int_100k[2]:.6f} с\n"
        f"   -> Интерполяция деградирует в {e_int_100k[1] / e_bin_100k[1]:.1f}x раз\n"
        f"      из-за сгущения ключей у нуля и длинного хвоста."
    )
    ax_sum.text(
        0.04, 0.5, summary_text,
        fontsize=9.8, fontfamily="monospace", verticalalignment="center",
        bbox=dict(boxstyle="round,pad=1.0", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.suptitle(
        f"ЛР 6. Сравнение линейного, бинарного и интерполяционного поиска (Вариант {variant})",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.965))

    out_path = Path(__file__).resolve().with_name(f"lab06_graphs_variant{variant}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nГрафики сохранены: {out_path.name}")
    return out_path


def run_benchmarks(seed: int, variant: int) -> None:
    """Замеры числа сравнений и времени для обоих распределений и обоих типов ключей."""
    print(f"\n=== БЕНЧМАРК (Вариант {variant}, Seed = {seed}) ===")
    rng = random.Random(seed)

    results: dict[str, dict[bool, dict[str, list[tuple[int, float, float]]]]] = {
        dist: {
            present: {name: [] for name, _ in ALGORITHMS}
            for present in (True, False)
        }
        for dist in ("uniform", "exponential")
    }

    for distribution in ("uniform", "exponential"):
        print(f"\nРаспределение: {distribution}")
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                for name, fn in ALGORITHMS:
                    cmps = mean_comparisons(fn, a, keys)
                    t = bench(fn, a, keys)
                    results[distribution][present][name].append((n, cmps, t))
                    print(
                        f"  n={n:>7}  ключ {label:<4}  {name:<13}"
                        f"  сравнений={cmps:>10.2f}  t={t:.6f} c"
                    )

    # Демонстрация наихудшего случая O(n) для интерполяционного поиска
    print("\n--- Худший случай интерполяционного поиска (выброс в конце массива: O(n)) ---")
    for wn in (500, 1_000, 2_000):
        worst_arr = list(range(wn - 1)) + [10**9]
        target = wn - 2
        idx_int, cmp_int = interpolation_search(worst_arr, target)
        idx_bin, cmp_bin = binary_search(worst_arr, target)
        assert idx_int == target and idx_bin == target
        print(
            f"  n={wn:>5}: interpolation сравнений={cmp_int:>6} "
            f"(~{cmp_int / wn:.2f}·n), binary сравнений={cmp_bin:>3}"
        )

    # Итоговые таблицы для отчёта
    print("\n=== СВОДКА НАКЛОНОВ LOG-LOG РЕГРЕССИИ (линейный поиск) ===")
    for dist in ("uniform", "exponential"):
        for present in (True, False):
            pts = results[dist][present]["linear"]
            slope_c = compute_slope([p[0] for p in pts], [p[1] for p in pts])
            slope_t = compute_slope([p[0] for p in pts], [p[2] for p in pts])
            lbl = "есть" if present else "нет"
            print(
                f"  {dist:<11} (ключ {lbl:<4}): наклон сравнений = {slope_c:.3f}, "
                f"наклон времени = {slope_t:.3f}"
            )

    plot_results(results, variant)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--variant",
        type=int,
        required=True,
        help="номер варианта (для seed = 30 + variant)",
    )
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)

    self_check()
    run_benchmarks(seed, args.variant)


if __name__ == "__main__":
    main()
