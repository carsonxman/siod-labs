#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 1. Верификация ИИ-сгенерированной сортировки (вариант 8, seed = 38).

Студент: Данилов Всеволод Александрович
Группа:  БВТ2503
Вариант: 8 (seed = 30 + 8 = 38)

Скрипт выполняет полную четырёхшаговую верификацию (docs/ai-verification.md):
  1. Проверка инвариантов сортировки (упорядоченность + мультимножество + иммутабельность входа).
  2. Прогон на репрезентативных классах входов (граничные, вырожденные, типовые с дубликатами и отрицательными числами).
  3. Сверка с эталоном sorted() на 300+ случайных входах с локализацией минимального контрпримера.
  4. Бенчмарк по методике docs/reproducibility.md (прогрев, 5 повторов, медиана) на 3 классах входов
     (random, sorted, reversed) с фиксацией деградации O(n^2) и RecursionError, расчётом наклонов
     log-log регрессии и построением графиков dz01_graphs_variant8.png.
  5. Повторная полная верификация исправленной версии dz01_fixed.py по тем же шагам 1–4.

Запуск:
    python dz01_verification.py --variant 8
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# 0. Загрузка проверяемого и исправленного модулей
# ---------------------------------------------------------------------------

AI_CODE_PATH = Path(__file__).with_name("dz01-ai-code.py")
FIXED_CODE_PATH = Path(__file__).with_name("dz01_fixed.py")


def load_quicksort_from(path: Path, module_name: str) -> Callable[[list[int]], list[int]]:
    """Загружает функцию quicksort из указанного файла через importlib."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить модуль: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quicksort


ai_quicksort = load_quicksort_from(AI_CODE_PATH, "dz01_ai_code")
fixed_quicksort = load_quicksort_from(FIXED_CODE_PATH, "dz01_fixed")


# ---------------------------------------------------------------------------
# 1. Шаг 1 методики: инварианты сортировки
# ---------------------------------------------------------------------------


def is_sorted(a: list[int]) -> bool:
    """Инвариант 1: последовательность упорядочена по неубыванию."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def same_multiset(a: list[int], b: list[int]) -> bool:
    """Инвариант 2: b — перестановка a (мультимножества элементов совпадают)."""
    return len(a) == len(b) and Counter(a) == Counter(b)


def check_invariants(original: list[int], result: list[int]) -> list[str]:
    """Возвращает список нарушенных инвариантов (пустой список — нарушений нет)."""
    violations: list[str] = []
    if not is_sorted(result):
        violations.append("нарушен порядок неубывания (is_sorted == False)")
    if not same_multiset(original, result):
        diff_missing = Counter(original) - Counter(result)
        diff_extra = Counter(result) - Counter(original)
        details = []
        if diff_missing:
            details.append(f"потеряны={dict(diff_missing)}")
        if diff_extra:
            details.append(f"лишние={dict(diff_extra)}")
        violations.append(
            f"нарушено мультимножество: len({len(original)})->{len(result)}; "
            + ", ".join(details)
        )
    return violations


# ---------------------------------------------------------------------------
# 2. Шаг 2 методики: репрезентативные тесты
# ---------------------------------------------------------------------------


def representative_cases(rng: random.Random) -> list[tuple[str, list[int]]]:
    """Именованные тестовые входы по классам методики КИМ-01."""
    return [
        ("граничный: пустой []", []),
        ("граничный: 1 элемент [42]", [42]),
        ("граничный: 2 различных (неупоряд.) [7, -3]", [7, -3]),
        ("граничный: 2 равных [5, 5]", [5, 5]),
        ("вырожденный: все равны [8]*6", [8, 8, 8, 8, 8, 8]),
        ("вырожденный: уже отсортирован (уникальные)", [-5, -1, 0, 3, 7, 12]),
        ("вырожденный: уже отсортирован (с дубликатами)", [-3, -3, 0, 2, 2, 2, 9]),
        ("вырожденный: обратно отсортирован (уникальные)", [12, 7, 3, 0, -1, -5]),
        ("вырожденный: обратно отсортирован (с дубликатами)", [9, 2, 2, 2, 0, -3, -3]),
        (
            "типовой: случайный с дубликатами и отрицательными (n=15)",
            [rng.randint(-5, 5) for _ in range(15)],
        ),
        (
            "типовой: случайный без дубликатов (перестановка n=12)",
            rng.sample(range(-20, 20), 12),
        ),
        (
            "типовой: много дубликатов, малый диапазон (n=30)",
            [rng.randint(-3, 3) for _ in range(30)],
        ),
    ]


def run_representative_tests(
    sort_fn: Callable[[list[int]], list[int]],
    rng: random.Random,
    label: str,
) -> int:
    """Прогоняет sort_fn по всем классам входов и печатает нарушения инвариантов."""
    print(f"\n=== Шаги 1–2. Репрезентативные тесты [{label}] ===")
    cases = representative_cases(rng)
    failed = 0
    for name, data in cases:
        snapshot = list(data)
        res = sort_fn(data)
        mutated = data != snapshot
        violations = check_invariants(snapshot, res)
        if mutated:
            violations.append("входной список был модифицирован (нарушение иммутабельности)")
        status = "OK" if not violations else "FAIL"
        if violations:
            failed += 1
        print(f"  [{status}] {name}")
        if violations:
            print(f"         вход={snapshot} -> выход={res}")
            for v in violations:
                print(f"         причина: {v}")
    print(f"Итого по репрезентативным тестам [{label}]: пройдено {len(cases) - failed}/{len(cases)}")
    return failed


# ---------------------------------------------------------------------------
# 3. Шаг 3 методики: сравнение с эталоном sorted()
# ---------------------------------------------------------------------------


def shrink_counterexample(
    sort_fn: Callable[[list[int]], list[int]],
    bad: list[int],
) -> list[int]:
    """Жадно сводит контрпример к минимальному по длине входу, где sort_fn(a) != sorted(a)."""
    cur = list(bad)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        for i in range(len(cur)):
            cand = cur[:i] + cur[i + 1 :]
            if sort_fn(cand) != sorted(cand):
                cur = cand
                changed = True
                break
    return cur


def compare_with_reference(
    sort_fn: Callable[[list[int]], list[int]],
    rng: random.Random,
    label: str,
    runs: int = 300,
) -> tuple[int, list[int] | None]:
    """Сверка sort_fn с sorted() на runs случайных входах разных размеров."""
    print(f"\n=== Шаг 3. Сравнение с эталоном sorted() [{label}, runs={runs}] ===")
    mismatches = 0
    first_bad: list[int] | None = None
    smallest_bad: list[int] | None = None
    printed_examples = 0

    for idx in range(runs):
        n = rng.randint(0, 40)
        # Чередуем узкий диапазон (частые дубликаты) и широкий диапазон
        hi_val = 5 if idx % 2 == 0 else 25
        data = [rng.randint(-hi_val, hi_val) for _ in range(n)]
        expected = sorted(data)
        actual = sort_fn(data)
        if actual != expected:
            mismatches += 1
            if first_bad is None:
                first_bad = list(data)
            if smallest_bad is None or len(data) < len(smallest_bad):
                smallest_bad = list(data)
            if printed_examples < 5:
                print(
                    f"  Расхождение #{mismatches} (тест {idx}, n={n}): "
                    f"вход={data} | получено={actual} | эталон={expected}"
                )
                printed_examples += 1

    print(f"Всего расхождений с sorted(): {mismatches} из {runs}")
    if smallest_bad is not None:
        minimal = shrink_counterexample(sort_fn, smallest_bad)
        print(
            f"Минимальный контрпример: вход={minimal} -> "
            f"sort_fn={sort_fn(minimal)} vs sorted={sorted(minimal)}"
        )
        return mismatches, minimal
    return mismatches, None


# ---------------------------------------------------------------------------
# 4. Шаг 4 методики: бенчмарк на трёх классах входов
# ---------------------------------------------------------------------------

SIZES_STARTER = [500, 1_000, 2_000, 4_000, 8_000]
SIZES_WORST_PROBE = [200, 400, 600, 800, 950, 1_000, 2_000]
SIZES_LARGE = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
INPUT_KINDS = ("random", "sorted", "reversed")


def make_input(rng: random.Random, n: int, kind: str, value_bound: int = 1000) -> list[int]:
    """Вход размера n одного из трёх классов: random / sorted / reversed."""
    a = [rng.randint(-value_bound, value_bound) for _ in range(n)]
    if kind == "sorted":
        a.sort()
    elif kind == "reversed":
        a.sort(reverse=True)
    return a


def make_distinct_input(rng: random.Random, n: int, kind: str) -> list[int]:
    """Вход размера n с уникальными элементами (для точной изоляции худшего случая)."""
    a = list(range(n))
    if kind == "random":
        rng.shuffle(a)
    elif kind == "reversed":
        a.reverse()
    return a


def bench(fn: Callable[[list[int]], list[int]], data: list[int], repeats: int = REPEATS) -> float:
    """Медиана времени выполнения fn(data) по repeats запускам, с прогревом."""
    fn(data)  # прогрев — не учитывается
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(data)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def find_recursion_threshold(fn: Callable[[list[int]], list[int]], kind: str) -> int | None:
    """Находит точный минимальный размер упорядоченного входа, вызывающий RecursionError."""
    for n in range(950, 1050):
        arr = list(range(n)) if kind == "sorted" else list(range(n - 1, -1, -1))
        try:
            fn(arr)
        except RecursionError:
            return n
    return None


def loglog_slope(sizes: list[int], times: list[float]) -> float:
    """Линейная регрессия log10(t) от log10(n) — эмпирический показатель степени k."""
    xs = np.log10(np.array(sizes, dtype=float))
    ys = np.log10(np.array(times, dtype=float))
    slope, _ = np.polyfit(xs, ys, 1)
    return float(slope)


def run_benchmarks_starter(
    sort_fn: Callable[[list[int]], list[int]],
    seed: int,
    sizes: list[int],
    label: str,
) -> dict[str, dict[int, float | None]]:
    """Замеры sort_fn по сетке sizes на трёх классах входов (make_input из стартера)."""
    print(f"\n=== Шаг 4. Бенчмарк [{label}] (диапазон [-1000, 1000], REPEATS={REPEATS}) ===")
    rng = random.Random(seed)
    results: dict[str, dict[int, float | None]] = {k: {} for k in INPUT_KINDS}
    for kind in INPUT_KINDS:
        print(f"\nкласс входа: {kind}")
        valid_n: list[int] = []
        valid_t: list[float] = []
        for n in sizes:
            data = make_input(rng, n, kind, value_bound=1000)
            try:
                t_med = bench(sort_fn, data)
                results[kind][n] = t_med
                valid_n.append(n)
                valid_t.append(t_med)
                print(f"  n={n:>6}  t={t_med:.6f} c")
            except RecursionError:
                results[kind][n] = None
                print(f"  n={n:>6}  RecursionError")
        if len(valid_n) >= 2:
            print(f"  -> наклон log-log (n={valid_n[0]}..{valid_n[-1]}): k = {loglog_slope(valid_n, valid_t):.3f}")
    return results


def run_benchmarks_distinct(
    sort_fn: Callable[[list[int]], list[int]],
    seed: int,
    sizes: list[int],
    label: str,
) -> dict[str, dict[int, float | None]]:
    """Замеры на уникальных элементах 0..n-1 для изоляции O(n^2) и порога RecursionError."""
    print(f"\n=== Шаг 4 (доп.). Бенчмарк на уникальных элементах [{label}] ===")
    rng = random.Random(seed)
    results: dict[str, dict[int, float | None]] = {k: {} for k in INPUT_KINDS}
    for kind in INPUT_KINDS:
        print(f"\nкласс входа (unique): {kind}")
        valid_n: list[int] = []
        valid_t: list[float] = []
        for n in sizes:
            data = make_distinct_input(rng, n, kind)
            try:
                t_med = bench(sort_fn, data)
                results[kind][n] = t_med
                valid_n.append(n)
                valid_t.append(t_med)
                print(f"  n={n:>6}  t={t_med:.6f} c")
            except RecursionError:
                results[kind][n] = None
                print(f"  n={n:>6}  RecursionError")
        if len(valid_n) >= 2:
            print(f"  -> наклон log-log (n={valid_n[0]}..{valid_n[-1]}): k = {loglog_slope(valid_n, valid_t):.3f}")
    return results


# ---------------------------------------------------------------------------
# 5. Построение графиков (log-log)
# ---------------------------------------------------------------------------


def plot_results(
    ai_distinct: dict[str, dict[int, float | None]],
    fixed_large: dict[str, dict[int, float | None]],
    fixed_distinct_probe: dict[str, dict[int, float | None]],
    crash_n: int,
    out_path: Path,
    seed: int,
) -> None:
    """Строит сводный log-log график деградации ИИ-кода и исправленной версии."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.35})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)

    colors = {"random": "#1f77b4", "sorted": "#2ca02c", "reversed": "#d62728"}
    labels_ru = {"random": "random", "sorted": "sorted", "reversed": "reversed"}

    # Панель 1: ИИ-код на уникальных элементах (до порога RecursionError)
    ax = axes[0]
    for kind in INPUT_KINDS:
        xs = [n for n, t in ai_distinct[kind].items() if t is not None]
        ys = [ai_distinct[kind][n] for n in xs]
        slope = loglog_slope(xs, ys) if len(xs) >= 2 else 0.0
        ax.loglog(
            xs,
            ys,
            marker="o",
            linewidth=2,
            color=colors[kind],
            label=f"{labels_ru[kind]} (k={slope:.2f})",
        )
    # Ориентир O(n^2) от точки sorted(200)
    if 200 in ai_distinct["sorted"] and ai_distinct["sorted"][200] is not None:
        base_n, base_t = 200, ai_distinct["sorted"][200]
        ref_x = np.array([200, 950], dtype=float)
        ref_y = base_t * (ref_x / base_n) ** 2
        ax.loglog(ref_x, ref_y, "--", color="gray", linewidth=1.3, label="ориентир O(n²)")
    ax.axvline(crash_n, color="#d62728", linestyle=":", linewidth=1.6, label=f"RecursionError (n={crash_n})")
    ax.set_title("ИИ-код (dz01-ai-code.py)\nДеградация до O(n²) и краш стека")
    ax.set_xlabel("Размер входа n (unique)")
    ax.set_ylabel("Медианное время, с")
    ax.legend(fontsize=8.5, loc="upper left")

    # Панель 2: Исправленный код (большие n = 1000..100000, уникальные элементы)
    ax = axes[1]
    for kind in INPUT_KINDS:
        xs = [n for n, t in fixed_large[kind].items() if t is not None]
        ys = [fixed_large[kind][n] for n in xs]
        slope = loglog_slope(xs, ys) if len(xs) >= 2 else 0.0
        ax.loglog(
            xs,
            ys,
            marker="s",
            linewidth=2,
            color=colors[kind],
            label=f"{labels_ru[kind]} (k={slope:.2f})",
        )
    # Ориентир O(n log n) от random(1000)
    if 1_000 in fixed_large["random"] and fixed_large["random"][1_000] is not None:
        base_n, base_t = 1_000, fixed_large["random"][1_000]
        ref_x = np.array([1_000, 100_000], dtype=float)
        ref_y = base_t * (ref_x * np.log2(ref_x)) / (base_n * math.log2(base_n))
        ax.loglog(ref_x, ref_y, "--", color="gray", linewidth=1.3, label="ориентир O(n log n)")
    ax.set_title("Исправленный код (dz01_fixed.py)\nСтабильный O(n log n) на всех классах")
    ax.set_xlabel("Размер входа n (unique)")
    ax.set_ylabel("Медианное время, с")
    ax.legend(fontsize=8.5, loc="upper left")

    # Панель 3: Прямое сравнение на sorted (unique): ИИ vs Исправленный
    ax = axes[2]
    xs_ai = [n for n, t in ai_distinct["sorted"].items() if t is not None]
    ys_ai = [ai_distinct["sorted"][n] for n in xs_ai]
    xs_fx = [n for n, t in fixed_distinct_probe["sorted"].items() if t is not None]
    ys_fx = [fixed_distinct_probe["sorted"][n] for n in xs_fx]
    ax.loglog(xs_ai, ys_ai, "o-", color="#d62728", linewidth=2, label="ИИ-код (sorted, O(n²))")
    ax.loglog(xs_fx, ys_fx, "s-", color="#2ca02c", linewidth=2, label="Исправленный (sorted, O(n log n))")
    ax.axvline(crash_n, color="#d62728", linestyle=":", linewidth=1.5, label=f"RecursionError ИИ-кода (n={crash_n})")
    ax.set_title("Сравнение на упорядоченном входе\n(уникальные элементы, 200..2000)")
    ax.set_xlabel("Размер входа n")
    ax.set_ylabel("Медианное время, с")
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        f"ДЗ 1. Верификация ИИ-сортировки — Вариант 8 (seed={seed})",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nГрафик сохранён: {out_path}")


# ---------------------------------------------------------------------------
# 6. Самопроверка каркаса верификации
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Проверяет вспомогательные функции до основной верификации."""
    assert is_sorted([]) and is_sorted([7]) and is_sorted([1, 2, 2, 3])
    assert not is_sorted([3, 1, 2])
    assert same_multiset([], []) and same_multiset([2, 1, 2], [1, 2, 2])
    assert not same_multiset([1, 1, 2], [1, 2, 2])
    assert check_invariants([2, 1, 2], [1, 2, 2]) == []
    assert len(check_invariants([2, 1, 2], [1, 2])) == 1
    rng = random.Random(0)
    for _ in range(100):
        a = [rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
        assert is_sorted(sorted(a))
        assert same_multiset(a, sorted(a))
    print("self_check (помощники верификации): OK")


# ---------------------------------------------------------------------------
# 7. Точка входа
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, default=8, help="номер варианта (по умолчанию 8)")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)

    print(f"=== ДЗ 1: Верификация ИИ-сгенерированной сортировки (Вариант {args.variant}, seed={seed}) ===")
    print(f"Python: {sys.version.split()[0]}, recursionlimit={sys.getrecursionlimit()}")
    self_check()

    # ----- ЧАСТЬ A: Верификация исходного ИИ-кода (dz01-ai-code.py) -----
    rng_ai = random.Random(seed)
    run_representative_tests(ai_quicksort, rng_ai, "ИИ-код dz01-ai-code.py")
    compare_with_reference(ai_quicksort, rng_ai, "ИИ-код dz01-ai-code.py", runs=300)

    ai_starter_bench = run_benchmarks_starter(
        ai_quicksort, seed, SIZES_STARTER, "ИИ-код dz01-ai-code.py (SIZES стартера)"
    )
    ai_distinct_bench = run_benchmarks_distinct(
        ai_quicksort, seed, SIZES_WORST_PROBE, "ИИ-код dz01-ai-code.py (уникальные)"
    )

    thresh_sorted = find_recursion_threshold(ai_quicksort, "sorted")
    thresh_rev = find_recursion_threshold(ai_quicksort, "reversed")
    print(
        f"\nТочный порог RecursionError (уникальные элементы): "
        f"sorted -> n={thresh_sorted}, reversed -> n={thresh_rev}"
    )

    # ----- ЧАСТЬ B: Повторная полная верификация исправленного кода (dz01_fixed.py) -----
    rng_fix = random.Random(seed)
    fail_fix = run_representative_tests(fixed_quicksort, rng_fix, "Исправленный dz01_fixed.py")
    mismatch_fix, _ = compare_with_reference(
        fixed_quicksort, rng_fix, "Исправленный dz01_fixed.py", runs=300
    )
    assert fail_fix == 0, "Исправленный код провалил репрезентативные тесты!"
    assert mismatch_fix == 0, "Исправленный код разошёлся с эталоном sorted()!"

    fixed_starter_bench = run_benchmarks_starter(
        fixed_quicksort, seed, SIZES_STARTER, "Исправленный dz01_fixed.py (SIZES стартера)"
    )
    fixed_distinct_probe = run_benchmarks_distinct(
        fixed_quicksort, seed, SIZES_WORST_PROBE, "Исправленный dz01_fixed.py (уникальные)"
    )
    fixed_large_bench = run_benchmarks_starter(
        fixed_quicksort, seed, SIZES_LARGE, "Исправленный dz01_fixed.py (большие N, [-1000, 1000])"
    )
    fixed_large_distinct = run_benchmarks_distinct(
        fixed_quicksort, seed, SIZES_LARGE, "Исправленный dz01_fixed.py (большие N, уникальные)"
    )

    # Проверка отсутствия деградации на all_equal большого размера (n=100_000)
    t_eq = bench(fixed_quicksort, [7] * 100_000)
    print(f"\nДоп. проверка all_equal (n=100_000) для dz01_fixed.py: t={t_eq:.6f} c (O(n))")

    # Построение графиков
    graph_path = Path(__file__).with_name(f"dz01_graphs_variant{args.variant}.png")
    crash_n = thresh_sorted if thresh_sorted is not None else 998
    plot_results(
        ai_distinct_bench,
        fixed_large_distinct,
        fixed_distinct_probe,
        crash_n,
        graph_path,
        seed,
    )


if __name__ == "__main__":
    main()
