#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура.

Студент: Данилов Всеволод Александрович
Группа:  БВТ2503
Вариант: 8 (seed = 30 + 8 = 38)

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон или шаблон длиннее текста возвращают ([], 0);
- таблица плохого символа строится словарём {символ: индекс} для поддержки
  произвольных символов Юникода;
- в Бойере–Муре реализованы обе эвристики — плохого символа и хорошего суффикса
  (требование уровня «10» рубрики).

Запуск:
    python lab07_substring_search.py --variant 8
"""
from __future__ import annotations

import argparse
import json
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
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Сложность:
      - лучший случай: O(n) (несовпадение на первом символе каждого сдвига);
      - средний случай на случайном тексте: O(n);
      - худший случай: O(n * m) (например, T = 'aaa...a', P = 'aaa...ab').
    Дополнительная память: O(1) (не считая списка результатов).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    occurrences: list[int] = []
    comparisons = 0
    for s in range(n - m + 1):
        matched = True
        for j in range(m):
            comparisons += 1
            if text[s + j] != pattern[j]:
                matched = False
                break
        if matched:
            occurrences.append(s)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Обоснование сложности O(m):
    - внешний цикл делает m - 1 итерацию;
    - переменная j (текущая длина совпадающего префикса) на каждой итерации
      внешнего цикла может увеличиться не более чем на 1 (суммарно <= m - 1 раз);
    - каждая итерация внутреннего цикла while строго уменьшает j >= 0 через j = pi[j - 1];
    - следовательно, суммарное число уменьшений j не превышает суммарного числа
      увеличений, и общее время построения составляет Theta(m).
    Дополнительная память: O(m).
    """
    m = len(pattern)
    if m == 0:
        return []

    pi = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта с использованием префикс-функции.

    После найденного вхождения (j == m) продолжаем по j = pi[j - 1],
    поэтому перекрывающиеся вхождения не теряются.
    Сложность:
      - препроцессинг: O(m);
      - поиск: строго O(n) во всех случаях (индекс текста i не откатывается,
        суммарное число сравнений символов не превосходит 2n);
      - итоговая сложность: O(n + m), дополнительная память: O(m).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    pi = prefix_function(pattern)
    occurrences: list[int] = []
    comparisons = 0
    j = 0

    for i in range(n):
        while j > 0:
            comparisons += 1
            if text[i] == pattern[j]:
                j += 1
                break
            j = pi[j - 1]
        else:
            comparisons += 1
            if text[i] == pattern[j]:
                j += 1

        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]

    return occurrences, comparisons


def rabin_karp_search(
    text: str,
    pattern: str,
    base: int = 256,
    mod: int = 1_000_000_007,
) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная проверка окна:
    равенство хешей по модулю не гарантирует равенства строк (возможны коллизии).
    Сложность:
      - средний случай: O(n + m) (при редких коллизиях и малом числе вхождений);
      - худший случай: O(n * m) (при множестве вхождений или множественных коллизиях
        хеша, когда посимвольная проверка запускается на каждом сдвиге).
    Дополнительная память: O(1) (не считая списка результатов).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    high_pow = pow(base, m - 1, mod)
    p_hash = 0
    w_hash = 0
    for i in range(m):
        p_hash = (p_hash * base + ord(pattern[i])) % mod
        w_hash = (w_hash * base + ord(text[i])) % mod

    occurrences: list[int] = []
    comparisons = 0

    for s in range(n - m + 1):
        if w_hash == p_hash:
            matched = True
            for j in range(m):
                comparisons += 1
                if text[s + j] != pattern[j]:
                    matched = False
                    break
            if matched:
                occurrences.append(s)

        if s < n - m:
            w_hash = (
                (w_hash - ord(text[s]) * high_pow) * base + ord(text[s + m])
            ) % mod

    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern (словарь для поддержки Юникода).
    Сложность построения: O(m).
    """
    table: dict[str, int] = {}
    for idx, ch in enumerate(pattern):
        table[ch] = idx
    return table


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица сдвигов хорошего суффикса длины m + 1 (алгоритм в O(m)).

    shift[j + 1] — безопасный сдвиг шаблона при несовпадении в позиции j (0 <= j < m).
    shift[0]     — наименьший период сдвига при полном совпадении шаблона
                   (сохраняет все перекрывающиеся вхождения).
    """
    m = len(pattern)
    if m == 0:
        return []

    shift = [0] * (m + 1)
    bpos = [0] * (m + 1)

    i = m
    j = m + 1
    bpos[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = bpos[j]
        i -= 1
        j -= 1
        bpos[i] = j

    j = bpos[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = bpos[j]

    return shift


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение справа налево, максимум сдвигов по двум
    эвристикам — плохого символа и хорошего суффикса.

    При полном совпадении сдвиг выполняется на good_suffix[0] (>= 1),
    благодаря чему перекрывающиеся вхождения не теряются.
    Сложность:
      - препроцессинг: O(m + |Sigma_P|);
      - лучший / средний случай (большой алфавит, длинный шаблон): O(n / m)
        сравнений (сублинейное число проверок символов!);
      - худший случай (множество вхождений / периодические структуры): O(n * m)
        без правила Галиля (для поиска всех вхождений).
    Дополнительная память: O(m + |Sigma_P|).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    bc = bad_char_table(pattern)
    gs = good_suffix_table(pattern)

    occurrences: list[int] = []
    comparisons = 0
    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[s + j]:
                break
            j -= 1

        if j < 0:
            occurrences.append(s)
            s += gs[0]
        else:
            bc_shift = j - bc.get(text[s + j], -1)
            gs_shift = gs[j + 1]
            s += max(1, bc_shift, gs_shift)

    return occurrences, comparisons


def boyer_moore_bad_char_only(text: str, pattern: str) -> tuple[list[int], int]:
    """Вариант Бойера–Мура только с эвристикой плохого символа
    (используется в дополнительном эксперименте для оценки эффекта хорошего суффикса).
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    bc = bad_char_table(pattern)
    occurrences: list[int] = []
    comparisons = 0
    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[s + j]:
                break
            j -= 1

        if j < 0:
            occurrences.append(s)
            s += 1
        else:
            bc_shift = j - bc.get(text[s + j], -1)
            s += max(1, bc_shift)

    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


ALGORITHMS: list[tuple[str, Callable[[str, str], tuple[list[int], int]]]] = [
    ("naive", naive_search),
    ("kmp", kmp_search),
    ("rabin_karp", rabin_karp_search),
    ("boyer_moore", boyer_moore_search),
]

ALGO_LABELS: dict[str, str] = {
    "naive": "Наивный поиск",
    "kmp": "КМП",
    "rabin_karp": "Рабин–Карп",
    "boyer_moore": "Бойер–Мур (BC+GS)",
}


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются).
    """
    if not pattern:
        return []
    result: list[int] = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def verify_invariants(
    text: str,
    pattern: str,
    occurrences: list[int],
    comparisons: int,
    name: str,
) -> None:
    """Проверка базовых инвариантов результата поиска подстроки."""
    assert comparisons >= 0, f"{name}: отрицательный счётчик сравнений"
    if not pattern or len(pattern) > len(text):
        assert occurrences == [] and comparisons == 0, (
            f"{name}: для пустого/длинного шаблона ожидалось ([], 0)"
        )
        return

    m = len(pattern)
    for k, pos in enumerate(occurrences):
        assert 0 <= pos <= len(text) - m, f"{name}: выход индекса {pos} за границы"
        assert text[pos : pos + m] == pattern, (
            f"{name}: ложное вхождение на позиции {pos}"
        )
        if k > 0:
            assert occurrences[k - 1] < pos, f"{name}: вхождения не упорядочены"


def self_check() -> None:
    """Граничные и типовые случаи, коллизии хеша и сверка с эталоном."""
    print("Запуск self_check (инварианты, граничные случаи, коллизии, эталон)...")

    # Эталон сам по себе должен вести себя ожидаемо
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []
    assert reference_occurrences("abc", "") == []

    # Префикс-функция: классические примеры
    assert prefix_function("") == []
    assert prefix_function("a") == [0]
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
    assert prefix_function("ababaca") == [0, 0, 1, 2, 3, 0, 1]

    # Таблица плохого символа и хорошего суффикса
    assert bad_char_table("abacaba") == {"a": 6, "b": 5, "c": 3}
    assert good_suffix_table("aa") == [1, 1, 2]
    assert good_suffix_table("abcab")[0] == 3

    edge_cases = [
        ("aaaa", "aa", [0, 1, 2]),
        ("aaaaaa", "aaa", [0, 1, 2, 3]),
        ("ababa", "aba", [0, 2]),
        ("abcabcab", "abcab", [0, 3]),
        ("abc", "abc", [0]),
        ("a", "a", [0]),
        ("abc", "abcd", []),
        ("", "a", []),
        ("abc", "", []),
        ("", "", []),
        ("проверка юникода: кириллица и 🚀🚀!", "🚀", [30, 31]),
        ("абракадабра", "абра", [0, 7]),
    ]

    for name, search in ALGORITHMS:
        for text, pattern, expected in edge_cases:
            occ, cmp_count = search(text, pattern)
            verify_invariants(text, pattern, occ, cmp_count, name)
            assert occ == expected, (
                f"{name}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert occ == reference_occurrences(text, pattern)

    # Проверка защиты Рабина–Карпа от коллизий при малом модуле (mod = 7)
    # На таком крошечном модуле коллизии происходят массово, но посимвольная
    # проверка обязана отбросить все ложные срабатывания.
    collision_text = "abacabadabacabaeabacabadabacabaf"
    for pat in ("aba", "cab", "dab", "zzz"):
        occ_rk, cmp_rk = rabin_karp_search(collision_text, pat, base=256, mod=7)
        expected = reference_occurrences(collision_text, pat)
        assert occ_rk == expected, f"RK collision failure for {pat!r}"
        assert cmp_rk >= len(expected) * len(pat)

    # Инвариант КМП: число сравнений символов строго не превышает 2 * len(text)
    worst_kmp_text = "a" * 500 + "b"
    occ_kmp, cmp_kmp = kmp_search(worst_kmp_text, "a" * 50 + "b")
    assert occ_kmp == [450]
    assert cmp_kmp <= 2 * len(worst_kmp_text)

    # Сверка с эталоном на 500 случайных строках над малым алфавитом и алфавитом a..d
    rng = random.Random(0)
    for trial in range(500):
        alphabet = "ab" if trial < 350 else "abcd"
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80)))
        pattern = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
        expected = reference_occurrences(text, pattern)
        for name, search in ALGORITHMS:
            occ, comparisons = search(text, pattern)
            verify_invariants(text, pattern, occ, comparisons, name)
            assert occ == expected, (
                f"{name}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
        occ_bc, cmp_bc = boyer_moore_bad_char_only(text, pattern)
        verify_invariants(text, pattern, occ_bc, cmp_bc, "boyer_moore_bc")
        assert occ_bc == expected

    print("self_check: OK (все тесты, инварианты и проверка коллизий пройдены)")


# ---------------------------------------------------------------------------
# 3. Генерация данных варианта, загрузка data/generated и бенчмарк
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 8, 16, 32, 64]
TEXT_SIZES_SCALING = [10_000, 30_000, 100_000, 300_000, 1_000_000]
REPEATS = 5

LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]
SMALL_ALPHABET_7 = "abcdefg"


def make_small_alphabet_text(rng: random.Random, length: int, alphabet: str = "ab") -> str:
    """Текст над малым алфавитом."""
    return "".join(rng.choice(alphabet) for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words: list[str] = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos : pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search: Callable[[str, str], tuple[list[int], int]], text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам с прогревом."""
    search(text, pattern)  # прогрев — не учитывается
    times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def find_generated_data_dir(explicit_dir: Path | None) -> Path | None:
    """Поиск каталога data/generated вверх по дереву (см. docs/reproducibility.md)."""
    if explicit_dir is not None:
        return explicit_dir if explicit_dir.is_dir() else None
    for base in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for parent in (base, *base.parents):
            candidate = parent / "data" / "generated"
            if candidate.is_dir():
                return candidate
    return None


def compute_slope(xs: list[int], ys: list[float]) -> float:
    """Наклон прямой в log-log координатах: log(y) = k * log(x) + b."""
    log_x = np.log(xs)
    log_y = np.log(ys)
    k, _ = np.polyfit(log_x, log_y, 1)
    return float(k)


def run_benchmarks(seed: int, variant: int, data_dir: Path | None) -> None:
    """Выполнение полного комплекса экспериментов ЛР 7 и построение графиков."""
    print(f"\n=== БЕНЧМАРК ЛР 7 (Вариант {variant}, Seed = {seed}) ===")
    rng = random.Random(seed)

    # -----------------------------------------------------------------------
    # Эксперимент 1: Сравнение при фиксированном |T| = 100 000 и |P| in [4..64]
    # -----------------------------------------------------------------------
    texts = {
        "small_ab": make_small_alphabet_text(rng, TEXT_SIZE, "ab"),
        "small_7": make_small_alphabet_text(rng, TEXT_SIZE, SMALL_ALPHABET_7),
        "natural": make_natural_text(rng, TEXT_SIZE),
    }
    text_titles = {
        "small_ab": "Малый двоичный алфавит {a, b} (|Σ|=2)",
        "small_7": "Малый алфавит {a..g} (|Σ|=7)",
        "natural": "Естественно-подобный текст (лексикон)",
    }

    # pattern_results[text_key][algo_name] -> list[(m, occ_count, comparisons, median_time)]
    pattern_results: dict[str, dict[str, list[tuple[int, int, int, float]]]] = {
        tk: {name: [] for name, _ in ALGORITHMS} for tk in texts
    }

    print("\n--- Эксперимент 1: Влияние длины шаблона |P| и алфавита (|T| = 100 000) ---")
    for tk, text in texts.items():
        print(f"\nТекст: {text_titles[tk]}, |T| = {len(text)}")
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start : start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            expected_occ = reference_occurrences(sample, pattern)
            print(f"  |P| = {m:>2}  (образец: {pattern[:16]!r}{'...' if m > 16 else ''})")
            for name, fn in ALGORITHMS:
                occ, cmps = fn(sample, pattern)
                assert occ == expected_occ, f"Несовпадение результата у {name}"
                t = bench(fn, sample, pattern)
                pattern_results[tk][name].append((m, len(occ), cmps, t))
                print(
                    f"    {ALGO_LABELS[name]:<20} вхождений={len(occ):>5}  "
                    f"сравнений={cmps:>9}  t={t:.6f} c"
                )

    # -----------------------------------------------------------------------
    # Эксперимент 2: Масштабирование от длины текста |T| in [10^4 .. 10^6]
    # -----------------------------------------------------------------------
    print("\n--- Эксперимент 2: Масштабирование от длины текста |T| (|P| = 16) ---")
    scaling_results: dict[str, dict[str, list[tuple[int, int, float]]]] = {
        "small_ab": {name: [] for name, _ in ALGORITHMS},
        "natural": {name: [] for name, _ in ALGORITHMS},
    }
    base_small_1m = make_small_alphabet_text(rng, TEXT_SIZES_SCALING[-1], "ab")
    base_nat_1m = make_natural_text(rng, TEXT_SIZES_SCALING[-1])
    scaling_bases = {"small_ab": base_small_1m, "natural": base_nat_1m}

    for tk, full_text in scaling_bases.items():
        print(f"\nМасштабирование ({text_titles[tk]}):")
        for n_len in TEXT_SIZES_SCALING:
            sub = full_text[:n_len]
            m = 16
            start = rng.randrange(0, len(sub) - m + 1)
            pattern = sub[start : start + m]
            sample = plant_pattern(rng, sub, pattern, 5)
            for name, fn in ALGORITHMS:
                occ, cmps = fn(sample, pattern)
                t = bench(fn, sample, pattern)
                scaling_results[tk][name].append((n_len, cmps, t))
                print(
                    f"  |T|={n_len:>8}  {ALGO_LABELS[name]:<20} "
                    f"вхождений={len(occ):>3}  сравнений={cmps:>9}  t={t:.6f} c"
                )

    print("\nНаклоны log-log регрессии по времени от |T|:")
    slopes: dict[str, dict[str, float]] = {"small_ab": {}, "natural": {}}
    for tk in ("small_ab", "natural"):
        for name, _ in ALGORITHMS:
            pts = scaling_results[tk][name]
            k_time = compute_slope([p[0] for p in pts], [p[2] for p in pts])
            k_cmp = compute_slope([p[0] for p in pts], [p[1] for p in pts])
            slopes[tk][name] = k_time
            print(
                f"  {tk:<9} {ALGO_LABELS[name]:<20} "
                f"k(время) = {k_time:.3f}, k(сравнения) = {k_cmp:.3f}"
            )

    # -----------------------------------------------------------------------
    # Эксперимент 3: Вырожденные и граничные случаи (наивный худший, коллизии RK, BC vs BC+GS)
    # -----------------------------------------------------------------------
    print("\n--- Эксперимент 3: Патологические случаи и роль хорошего суффикса ---")
    adv_text = "a" * 20_000
    adv_pat_suffix_b = "a" * 49 + "b"
    adv_pat_prefix_b = "b" + "a" * 49

    print("  Случай А: T = 'a'*20000, P = 'a'*49 + 'b' (худший для наивного поиска)")
    for name, fn in ALGORITHMS:
        occ, cmps = fn(adv_text, adv_pat_suffix_b)
        t = bench(fn, adv_text, adv_pat_suffix_b)
        assert occ == []
        print(f"    {ALGO_LABELS[name]:<20} сравнений={cmps:>10}  t={t:.6f} c")

    print("  Случай Б: T = 'a'*20000, P = 'b' + 'a'*49 (худший для эвристики БМ без Галиля)")
    for label, fn in (
        ("Наивный поиск", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("БМ (только BC)", boyer_moore_bad_char_only),
        ("БМ (BC + GS)", boyer_moore_search),
    ):
        occ, cmps = fn(adv_text, adv_pat_prefix_b)
        t = bench(fn, adv_text, adv_pat_prefix_b)
        assert occ == []
        print(f"    {label:<20} сравнений={cmps:>10}  t={t:.6f} c")

    print("  Случай В: Влияние модуля на коллизии Рабина–Карпа (|T| = 20 000, |P| = 16)")
    rk_text = texts["small_ab"][:20_000]
    rk_pat = rk_text[100:116]
    for mod_val in (13, 1_009, 1_000_000_007):
        occ_rk, cmp_rk = rabin_karp_search(rk_text, rk_pat, base=256, mod=mod_val)
        assert occ_rk == reference_occurrences(rk_text, rk_pat)
        print(f"    mod = {mod_val:<12} вхождений={len(occ_rk):>3}  сравнений={cmp_rk:>8}")

    # -----------------------------------------------------------------------
    # Эксперимент 4: Набор данных data/generated (scripts/generate_data.py)
    # -----------------------------------------------------------------------
    gen_dir = find_generated_data_dir(data_dir)
    if gen_dir is not None and (gen_dir / "patterns.txt").is_file():
        manifest_path = gen_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("variant") != variant:
                raise RuntimeError(
                    f"В {gen_dir} лежат данные варианта {manifest.get('variant')}, "
                    f"а запрошен вариант {variant}. Запустите: "
                    f"python scripts/generate_data.py --variant {variant} --only texts"
                )
        print(f"\n--- Эксперимент 4: Официальные данные варианта {variant} ({gen_dir}) ---")
        loaded_texts = {
            fname: (gen_dir / fname).read_text(encoding="utf-8").rstrip("\r\n")
            for fname in ("texts_small_alphabet.txt", "texts_natural.txt")
        }
        pattern_lines = [
            line.split("\t", 1)
            for line in (gen_dir / "patterns.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for fname, pat in pattern_lines:
            txt = loaded_texts[fname]
            ref = reference_occurrences(txt, pat)
            print(f"  Файл: {fname} (|T|={len(txt)}), |P|={len(pat)} ({pat!r}), вхождений={len(ref)}")
            for name, fn in ALGORITHMS:
                occ, cmps = fn(txt, pat)
                assert occ == ref, f"{name}: расхождение на сгенерированном наборе {fname}"
                t = bench(fn, txt, pat)
                print(f"    {ALGO_LABELS[name]:<20} сравнений={cmps:>10}  t={t:.6f} c")
    else:
        print("\n[Примечание] Каталог data/generated с текстами не найден — Эксперимент 4 пропущен.")

    plot_results(pattern_results, scaling_results, slopes, variant)


def plot_results(
    pattern_results: dict[str, dict[str, list[tuple[int, int, int, float]]]],
    scaling_results: dict[str, dict[str, list[tuple[int, int, float]]]],
    slopes: dict[str, dict[str, float]],
    variant: int,
) -> Path:
    """Построение 6-панельного графика ЛР 7 (сравнения и время от |P|, масштабирование по |T|)."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))

    colors = {
        "naive": "#d62728",
        "kmp": "#1f77b4",
        "rabin_karp": "#ff7f0e",
        "boyer_moore": "#2ca02c",
    }
    markers = {
        "naive": "o",
        "kmp": "s",
        "rabin_karp": "^",
        "boyer_moore": "D",
    }

    # Верхний и средний ряды: зависимости от |P| для small_ab и natural
    configs = [
        ("small_ab", "Малый алфавит {a, b} (|Σ| = 2, |T| = 100 000)", 0),
        ("natural", "Естественно-подобный текст (|T| = 100 000)", 1),
    ]
    for tk, title, col in configs:
        ax_cmp = axes[0, col]
        ax_time = axes[1, col]
        for name, _ in ALGORITHMS:
            pts = pattern_results[tk][name]
            ms = [p[0] for p in pts]
            cmps = [p[2] for p in pts]
            ts_ms = [p[3] * 1000.0 for p in pts]
            ax_cmp.plot(
                ms, cmps, marker=markers[name], color=colors[name],
                linewidth=2.0, markersize=6, label=ALGO_LABELS[name],
            )
            ax_time.plot(
                ms, ts_ms, marker=markers[name], color=colors[name],
                linewidth=2.0, markersize=6, label=ALGO_LABELS[name],
            )

        ax_cmp.set_xscale("log", base=2)
        ax_cmp.set_yscale("log")
        ax_cmp.set_xticks(PATTERN_LENGTHS)
        ax_cmp.set_xticklabels([str(m) for m in PATTERN_LENGTHS])
        ax_cmp.set_xlabel("Длина шаблона |P| (шкала log₂)", fontsize=10)
        ax_cmp.set_ylabel("Число сравнений символов (log)", fontsize=10)
        ax_cmp.set_title(f"{title}\nЧисло сравнений символов от |P|", fontsize=11, fontweight="bold")
        ax_cmp.grid(True, which="both", alpha=0.3)
        ax_cmp.legend(fontsize=8.5, loc="best")

        ax_time.set_xscale("log", base=2)
        ax_time.set_xticks(PATTERN_LENGTHS)
        ax_time.set_xticklabels([str(m) for m in PATTERN_LENGTHS])
        ax_time.set_xlabel("Длина шаблона |P| (шкала log₂)", fontsize=10)
        ax_time.set_ylabel("Медианное время выполнения, мс", fontsize=10)
        ax_time.set_title(f"{title}\nВремя поиска от |P|", fontsize=11, fontweight="bold")
        ax_time.grid(True, which="both", alpha=0.3)
        ax_time.legend(fontsize=8.5, loc="best")

    # Нижний левый график: масштабирование по |T| в log-log (natural)
    ax_scale = axes[2, 0]
    for name, _ in ALGORITHMS:
        pts = scaling_results["natural"][name]
        xs = [p[0] for p in pts]
        ts = [p[2] for p in pts]
        k = slopes["natural"][name]
        ax_scale.plot(
            xs, ts, marker=markers[name], color=colors[name],
            linewidth=2.0, markersize=6,
            label=f"{ALGO_LABELS[name]} (k={k:.2f})",
        )
    ax_scale.set_xscale("log")
    ax_scale.set_yscale("log")
    ax_scale.set_xlabel("Длина текста |T| (log)", fontsize=10)
    ax_scale.set_ylabel("Медианное время, с (log)", fontsize=10)
    ax_scale.set_title(
        "Масштабирование по длине текста |T| (естественный текст, |P|=16)\n"
        "Log-log график: подтверждение линейной асимптотики Θ(n)",
        fontsize=10.5, fontweight="bold",
    )
    ax_scale.grid(True, which="both", alpha=0.3)
    ax_scale.legend(fontsize=8.5, loc="upper left")

    # Нижний правый блок: сводная карточка Варианта 8
    ax_sum = axes[2, 1]
    ax_sum.axis("off")

    ab64 = {name: pattern_results["small_ab"][name][-1] for name, _ in ALGORITHMS}
    nat64 = {name: pattern_results["natural"][name][-1] for name, _ in ALGORITHMS}
    ab4 = {name: pattern_results["small_ab"][name][0] for name, _ in ALGORITHMS}
    nat4 = {name: pattern_results["natural"][name][0] for name, _ in ALGORITHMS}

    summary_text = (
        f"ЛАБОРАТОРНАЯ РАБОТА № 7\n"
        f"Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура\n"
        f"{'=' * 54}\n"
        f"• Студент: Данилов Всеволод Александрович (БВТ2503)\n"
        f"• Вариант: {variant} (seed = {30 + variant})\n"
        f"• Текст: |T| = {TEXT_SIZE:,}, |P| ∈ {PATTERN_LENGTHS}, повторов = {REPEATS}\n"
        f"{'-' * 54}\n"
        f"1. Малый алфавит {{a, b}} (|P| = 4 -> |P| = 64):\n"
        f"   • Наивный:    {ab4['naive'][2]:>7} -> {ab64['naive'][2]:>7} сравн.\n"
        f"   • КМП:        {ab4['kmp'][2]:>7} -> {ab64['kmp'][2]:>7} сравн.\n"
        f"   • Рабин–Карп: {ab4['rabin_karp'][2]:>7} -> {ab64['rabin_karp'][2]:>7} сравн.\n"
        f"   • Бойер–Мур:  {ab4['boyer_moore'][2]:>7} -> {ab64['boyer_moore'][2]:>7} сравн.\n"
        f"   -> При |P|=64 БМ делает в {ab64['naive'][2] / ab64['boyer_moore'][2]:.1f}x меньше\n"
        f"      сравнений, чем наивный, и в {ab64['kmp'][2] / ab64['boyer_moore'][2]:.1f}x меньше КМП.\n\n"
        f"2. Естественный текст (|P| = 4 -> |P| = 64):\n"
        f"   • Наивный:    {nat4['naive'][2]:>7} -> {nat64['naive'][2]:>7} сравн.\n"
        f"   • КМП:        {nat4['kmp'][2]:>7} -> {nat64['kmp'][2]:>7} сравн.\n"
        f"   • Рабин–Карп: {nat4['rabin_karp'][2]:>7} -> {nat64['rabin_karp'][2]:>7} сравн.\n"
        f"   • Бойер–Мур:  {nat4['boyer_moore'][2]:>7} -> {nat64['boyer_moore'][2]:>7} сравн.\n"
        f"   -> При |P|=64 БМ делает лишь {nat64['boyer_moore'][2] / TEXT_SIZE:.3f} сравн./символ\n"
        f"      (сублинейное число проверок O(n/m)!)."
    )
    ax_sum.text(
        0.02, 0.5, summary_text,
        fontsize=9.3, fontfamily="monospace", verticalalignment="center",
        bbox=dict(boxstyle="round,pad=0.9", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.suptitle(
        f"ЛР 7. Сравнение алгоритмов поиска подстрок (Вариант {variant})",
        fontsize=14, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.965))

    out_path = Path(__file__).resolve().with_name(f"lab07_graphs_variant{variant}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nГрафики сохранены: {out_path.name}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--variant",
        type=int,
        required=True,
        help="номер варианта (для seed = 30 + variant)",
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=None,
        help="путь к каталогу сгенерированных данных (по умолчанию поиск data/generated)",
    )
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    np.random.seed(seed)

    self_check()
    run_benchmarks(seed, args.variant, args.data)


if __name__ == "__main__":
    main()
