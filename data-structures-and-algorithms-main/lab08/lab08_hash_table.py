#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием.

Студент: Данилов Всеволод Александрович
Группа:  БВТ2503
Вариант: 8 (seed = 30 + 8 = 38)

Реализует:
- полиномиальную хеш-функцию по схеме Горнера (poly_hash) и заведомо плохую
  хеш-функцию по первому символу (bad_hash);
- класс HashTable с отдельными цепочками, операциями put, get, delete, __len__
  и автоматическим rehash при load_factor > 0.75;
- программную проверку инвариантов (check_invariants) и верификацию с эталоном
  dict (self_check);
- эксперименты: распределение длин цепочек, зависимость времени get/put от α,
  амортизированное масштабирование при rehash и генерацию графиков.

Запуск:
    python lab08_hash_table.py --variant 8
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import string
import sys
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру латинского алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по схеме Горнера по модулю mod.

    h(s) = (s[0]*P^(k-1) + s[1]*P^(k-2) + ... + s[k-1]) mod mod.
    Взятие остатка на каждом шаге удерживает промежуточные значения в [0, mod - 1]
    и предотвращает рост длинных целых чисел в Python.
    Сложность: Theta(len(key)), доп. память: O(1).
    """
    h = 0
    for ch in key:
        h = (h * P + ord(ch)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: зависит только от первого символа ключа.

    Все ключи с одинаковым первым символом попадают в один и тот же бакет,
    что приводит к вырождению цепочек.
    """
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица с отдельным цепочечным хешированием.

    Инварианты (проверяются в check_invariants):
      1) каждая пара (key, value) находится в бакете hash_fn(key, len(_buckets));
      2) сумма длин всех цепочек равна len(table);
      3) все ключи в таблице уникальны;
      4) при включённом rehash (max_load_factor < inf) для непустой таблицы
         load_factor <= max_load_factor.
    """

    INITIAL_CAPACITY = 8

    def __init__(
        self,
        capacity: int = INITIAL_CAPACITY,
        hash_fn: Callable[[str, int], int] = poly_hash,
        max_load_factor: float = 0.75,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity должен быть >= 1")
        if max_load_factor <= 0:
            raise ValueError("max_load_factor должен быть > 0")
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # max_load_factor=float("inf") отключает rehash для экспериментов с фиксированным α
        self._max_load_factor = max_load_factor
        self.rehash_count = 0

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    @property
    def capacity(self) -> int:
        """Текущее число бакетов."""
        return len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару (key, value) или обновить значение существующего ключа.

        При добавлении нового ключа и превышении max_load_factor выполняет _rehash().
        Средняя сложность: O(1 + α), при α <= 0.75 — O(1) амортизированно.
        Худший случай (все ключи в одном бакете): O(n).
        """
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (existing_key, _existing_val) in enumerate(bucket):
            if existing_key == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключ отсутствует.

        Средняя сложность: O(1 + α), худший случай: O(n).
        """
        bucket = self._buckets[self._bucket_index(key)]
        for existing_key, existing_val in bucket:
            if existing_key == key:
                return existing_val
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ из таблицы; при отсутствии ключа возбудить KeyError.

        Средняя сложность: O(1 + α), худший случай: O(n).
        """
        bucket = self._buckets[self._bucket_index(key)]
        for i, (existing_key, _existing_val) in enumerate(bucket):
            if existing_key == key:
                # Удаление обменом с последним элементом цепочки за O(1)
                bucket[i] = bucket[-1]
                bucket.pop()
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: str) -> bool:
        bucket = self._buckets[self._bucket_index(key)]
        return any(existing_key == key for existing_key, _ in bucket)

    def _rehash(self) -> None:
        """Удвоить число бакетов и перераспределить все пары по новым индексам."""
        new_capacity = len(self._buckets) * 2
        new_buckets: list[list[tuple[str, object]]] = [[] for _ in range(new_capacity)]
        hash_fn = self._hash_fn
        for bucket in self._buckets:
            for key, value in bucket:
                new_buckets[hash_fn(key, new_capacity)].append((key, value))
        self._buckets = new_buckets
        self.rehash_count += 1

    def chain_lengths(self) -> list[int]:
        """Вернуть список длин всех цепочек (бакетов)."""
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


def check_invariants(table: HashTable) -> None:
    """Программная проверка всех инвариантов таблицы."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert table._hash_fn(key, n_buckets) == i, (
                f"ключ {key!r} лежит в бакете {i}, ожидался {table._hash_fn(key, n_buckets)}"
            )
            assert key not in seen, f"ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table), (
        "сумма длин цепочек не равна размеру таблицы"
    )
    if not math.isinf(table._max_load_factor) and len(table) > 0:
        assert table.load_factor <= table._max_load_factor, (
            f"load_factor={table.load_factor:.3f} > {table._max_load_factor}"
        )


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """Сгенерировать n различных случайных строковых ключей заданной длины."""
    keys: set[str] = set()
    alphabet = string.ascii_lowercase
    while len(keys) < n:
        keys.add("".join(rng.choice(alphabet) for _ in range(length)))
    return list(keys)


def self_check() -> None:
    """Граничные и типовые случаи + сверка поведения с эталоном dict."""
    # 1. Базовые операции и граничные случаи
    t = HashTable()
    assert len(t) == 0
    assert t.get("нет") is None
    assert t.get("нет", -1) == -1
    assert "нет" not in t

    t.put("", "empty")
    t.put("ключ", 123)
    t.put("🚀", [1, 2, 3])
    assert len(t) == 3
    assert t.get("") == "empty"
    assert t.get("ключ") == 123
    assert t.get("🚀") == [1, 2, 3]
    assert "ключ" in t

    t.put("a", 1)
    t.put("a", 2)  # обновление без дубликата и без роста размера
    assert len(t) == 4 and t.get("a") == 2
    t.delete("a")
    t.delete("")
    t.delete("ключ")
    t.delete("🚀")
    assert len(t) == 0
    check_invariants(t)

    try:
        t.delete("a")
        raise AssertionError("delete отсутствующего ключа обязан возбудить KeyError")
    except KeyError:
        pass

    # 2. Таблица с 1 бакетом (принудительные коллизии) и проверка порога rehash
    t_one = HashTable(capacity=1, max_load_factor=float("inf"))
    for k in ["k1", "k2", "k3", "k4"]:
        t_one.put(k, k.upper())
    assert len(t_one) == 4
    t_one.delete("k2")
    assert "k2" not in t_one and t_one.get("k3") == "K3"
    check_invariants(t_one)

    # Обновление существующего ключа на границе load_factor не должно вызывать rehash
    t_edge = HashTable(capacity=4, max_load_factor=0.75)
    for idx, k in enumerate(["x", "y", "z"]):
        t_edge.put(k, idx)
    assert t_edge.load_factor == 0.75 and t_edge.rehash_count == 0
    t_edge.put("y", 99)
    assert t_edge.rehash_count == 0 and t_edge.get("y") == 99
    t_edge.put("w", 100)  # α = 4/4 = 1.0 > 0.75 -> rehash в 8 бакетов
    assert t_edge.rehash_count == 1 and t_edge.capacity == 8 and t_edge.load_factor == 0.5
    check_invariants(t_edge)

    # 3. Массовый rehash на 1000 ключах
    t_mass = HashTable()
    rng = random.Random(0)
    mass_keys = random_keys(rng, 1000)
    for i, key in enumerate(mass_keys):
        t_mass.put(key, i)
    assert len(t_mass) == 1000
    assert t_mass.load_factor <= t_mass._max_load_factor
    assert t_mass.rehash_count > 0
    for i, key in enumerate(mass_keys):
        assert t_mass.get(key) == i
    check_invariants(t_mass)

    # 4. Сверка с эталоном dict на 5000 случайных операциях
    t_rand, etalon = HashTable(), {}
    pool = random_keys(rng, 80)
    for step in range(5000):
        key = rng.choice(pool)
        op = rng.random()
        if op < 0.50:
            value = rng.randint(0, 10_000)
            t_rand.put(key, value)
            etalon[key] = value
        elif op < 0.80:
            assert t_rand.get(key, -1) == etalon.get(key, -1)
            assert (key in t_rand) == (key in etalon)
        else:
            if key in etalon:
                t_rand.delete(key)
                del etalon[key]
            else:
                try:
                    t_rand.delete(key)
                    raise AssertionError("ожидался KeyError")
                except KeyError:
                    pass
        assert len(t_rand) == len(etalon)
        if step % 500 == 0:
            check_invariants(t_rand)

    for key in pool:
        assert t_rand.get(key, -1) == etalon.get(key, -1)
    check_invariants(t_rand)
    print("self_check: OK (инварианты, граничные случаи, rehash и сверка с dict на 5000 операциях)")


# ---------------------------------------------------------------------------
# 4. Эксперимент 1: гистограмма длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(
    seed: int, n_keys: int = 2000, capacity: int = 512
) -> dict[str, dict[str, object]]:
    """Распределение длин цепочек: poly_hash против bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    results: dict[str, dict[str, object]] = {}

    print(f"\n=== Эксперимент 1: распределение длин цепочек (N={n_keys}, бакетов={capacity}, alpha={n_keys/capacity:.2f}) ===")
    for name, fn in [("poly_hash", poly_hash), ("bad_hash", bad_hash)]:
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        empty_cnt = lengths.count(0)
        non_empty = capacity - empty_cnt
        mean_len = statistics.mean(lengths)
        stdev_len = statistics.stdev(lengths)
        max_len = max(lengths)
        results[name] = {
            "lengths": lengths,
            "empty": empty_cnt,
            "non_empty": non_empty,
            "mean": mean_len,
            "stdev": stdev_len,
            "max": max_len,
        }
        print(
            f"  {name:<10} | max={max_len:3d} | mean={mean_len:.2f} | std={stdev_len:5.2f} "
            f"| пустых={empty_cnt:3d}/{capacity} ({empty_cnt / capacity * 100:5.1f}%)"
        )
    return results


# ---------------------------------------------------------------------------
# 5. Эксперимент 2: среднее время операций get/put от α + сравнение с dict
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0]
CAPACITY = 4096
N_PROBES = 1000
REPEATS = 5


def bench(fn: Callable[[], None]) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам с прогревом."""
    fn()  # прогрев
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> list[dict[str, float]]:
    """Замеры времени get (hit/miss) и put при разных α, сравнение с dict."""
    rng = random.Random(seed + 100)
    rows: list[dict[str, float]] = []

    print(
        f"\n=== Эксперимент 2: время операций от alpha "
        f"(бакетов={CAPACITY}, запросов={N_PROBES}, повторов={REPEATS}, медиана) ==="
    )
    print(
        "  alpha | get_hit HT | get_hit dict | get_miss HT | get_miss dict | put HT  | put dict"
    )
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        all_keys = random_keys(rng, n + N_PROBES)
        keys = all_keys[:n]
        miss_keys = all_keys[n:]

        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon: dict[str, int] = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0

        hit_probes = [rng.choice(keys) for _ in range(N_PROBES)]
        # Ключи для замера put (обновление/вставка в рамках заданного α)
        put_probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_hit_ht() -> None:
            for k in hit_probes:
                table.get(k)

        def probe_hit_dict() -> None:
            for k in hit_probes:
                etalon.get(k)

        def probe_miss_ht() -> None:
            for k in miss_keys:
                table.get(k)

        def probe_miss_dict() -> None:
            for k in miss_keys:
                etalon.get(k)

        def probe_put_ht() -> None:
            for k in put_probes:
                table.put(k, 1)

        def probe_put_dict() -> None:
            for k in put_probes:
                etalon[k] = 1

        t_hit_ht = bench(probe_hit_ht) / N_PROBES * 1e6
        t_hit_dict = bench(probe_hit_dict) / N_PROBES * 1e6
        t_miss_ht = bench(probe_miss_ht) / N_PROBES * 1e6
        t_miss_dict = bench(probe_miss_dict) / N_PROBES * 1e6
        t_put_ht = bench(probe_put_ht) / N_PROBES * 1e6
        t_put_dict = bench(probe_put_dict) / N_PROBES * 1e6

        row = {
            "alpha": alpha,
            "n": n,
            "get_hit_ht": t_hit_ht,
            "get_hit_dict": t_hit_dict,
            "get_miss_ht": t_miss_ht,
            "get_miss_dict": t_miss_dict,
            "put_ht": t_put_ht,
            "put_dict": t_put_dict,
        }
        rows.append(row)
        print(
            f"  {alpha:5.2f} | {t_hit_ht:8.3f}   | {t_hit_dict:10.3f}   | "
            f"{t_miss_ht:9.3f}   | {t_miss_dict:11.3f}   | {t_put_ht:6.3f}  | {t_put_dict:7.3f}"
        )
    return rows


# ---------------------------------------------------------------------------
# 6. Эксперимент 3: амортизированная стоимость вставки с rehash
# ---------------------------------------------------------------------------


def rehash_scaling_experiment(seed: int) -> list[dict[str, float]]:
    """Масштабирование массовой вставки N ключей с автоматическим rehash при α > 0.75."""
    rng = random.Random(seed + 200)
    sizes = [1_000, 5_000, 10_000, 50_000, 100_000]
    max_keys = random_keys(rng, max(sizes))
    rows: list[dict[str, float]] = []

    print("\n=== Эксперимент 3: масштабирование вставки с rehash (alpha <= 0.75) ===")
    print("       N | rehashes | cap_final | alpha_final | HT total (с) | HT us/op | dict us/op")
    for n in sizes:
        keys = max_keys[:n]
        diag: dict[str, int | float] = {}

        def insert_ht() -> None:
            ht = HashTable()
            for k in keys:
                ht.put(k, 1)
            diag["rehashes"] = ht.rehash_count
            diag["cap"] = ht.capacity
            diag["alpha"] = ht.load_factor

        def insert_dict() -> None:
            d: dict[str, int] = {}
            for k in keys:
                d[k] = 1

        t_ht = bench(insert_ht)
        t_dict = bench(insert_dict)
        ht_us = t_ht / n * 1e6
        dict_us = t_dict / n * 1e6

        row = {
            "n": n,
            "rehashes": int(diag["rehashes"]),
            "capacity": int(diag["cap"]),
            "alpha": float(diag["alpha"]),
            "t_ht": t_ht,
            "ht_us": ht_us,
            "dict_us": dict_us,
        }
        rows.append(row)
        print(
            f"  {n:6d} | {row['rehashes']:8d} | {row['capacity']:9d} | {row['alpha']:11.3f} | "
            f"{t_ht:12.5f} | {ht_us:8.3f} | {dict_us:9.3f}"
        )
    return rows


# ---------------------------------------------------------------------------
# 7. Построение графиков
# ---------------------------------------------------------------------------


def generate_plots(
    chain_res: dict[str, dict[str, object]],
    alpha_rows: list[dict[str, float]],
    rehash_rows: list[dict[str, float]],
    out_path: Path,
) -> None:
    """Построить 4-панельный отчётный график и сохранить в PNG."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=160)
    fig.suptitle(
        "ЛР 8. Хеш-таблица с отдельными цепочками (Вариант 8, seed = 38)",
        fontsize=13,
        fontweight="bold",
    )

    # Панель 1: гистограмма длин цепочек для poly_hash + Пуассон(lambda=2000/512)
    ax1 = axes[0, 0]
    poly_lengths: list[int] = chain_res["poly_hash"]["lengths"]  # type: ignore[assignment]
    max_p = max(poly_lengths)
    bins_p = np.arange(-0.5, max_p + 1.5, 1.0)
    ax1.hist(poly_lengths, bins=bins_p, color="#2563eb", alpha=0.78, edgecolor="white", label="poly_hash (факт)")
    lam = len(poly_lengths) and (sum(poly_lengths) / len(poly_lengths))
    xs = np.arange(0, max_p + 1)
    poisson_expected = [
        len(poly_lengths) * (math.exp(-lam) * (lam ** k) / math.factorial(k)) for k in xs
    ]
    ax1.plot(xs, poisson_expected, "o--", color="#dc2626", linewidth=1.6, markersize=4, label=f"Пуассон(λ={lam:.2f})")
    ax1.set_title(
        f"poly_hash: max={chain_res['poly_hash']['max']}, "
        f"пустых={chain_res['poly_hash']['empty']}/512"
    )
    ax1.set_xlabel("Длина цепочки (элементов в бакете)")
    ax1.set_ylabel("Количество бакетов")
    ax1.legend()

    # Панель 2: гистограмма длин цепочек для bad_hash
    ax2 = axes[0, 1]
    bad_lengths: list[int] = chain_res["bad_hash"]["lengths"]  # type: ignore[assignment]
    non_zero_bad = [x for x in bad_lengths if x > 0]
    ax2.hist(bad_lengths, bins=25, color="#ea580c", alpha=0.82, edgecolor="white", label="Все 512 бакетов")
    ax2.set_title(
        f"bad_hash: max={chain_res['bad_hash']['max']}, "
        f"пустых={chain_res['bad_hash']['empty']}/512 "
        f"(активно {len(non_zero_bad)} бакетов)"
    )
    ax2.set_xlabel("Длина цепочки (элементов в бакете)")
    ax2.set_ylabel("Количество бакетов (лог. шкала)")
    ax2.set_yscale("log")
    ax2.legend()

    # Панель 3: время get (hit/miss) и put от alpha
    ax3 = axes[1, 0]
    alphas = [r["alpha"] for r in alpha_rows]
    ax3.plot(alphas, [r["get_hit_ht"] for r in alpha_rows], "o-", color="#2563eb", label="HashTable.get (hit)")
    ax3.plot(alphas, [r["get_miss_ht"] for r in alpha_rows], "s-", color="#dc2626", label="HashTable.get (miss)")
    ax3.plot(alphas, [r["put_ht"] for r in alpha_rows], "^--", color="#059669", label="HashTable.put (update)")
    ax3.plot(alphas, [r["get_hit_dict"] for r in alpha_rows], "o:", color="#6b7280", label="dict.get (эталон)")
    ax3.axvline(0.75, color="#9333ea", linestyle="-.", linewidth=1.2, label="Порог rehash (α = 0.75)")
    ax3.set_title("Среднее время операций от коэффициента загрузки α")
    ax3.set_xlabel("Коэффициент загрузки α = N / M")
    ax3.set_ylabel("Время на операцию, мкс")
    ax3.legend(fontsize=8.5)

    # Панель 4: амортизированное время вставки на 1 ключ при rehash
    ax4 = axes[1, 1]
    ns = [r["n"] for r in rehash_rows]
    ax4.plot(ns, [r["ht_us"] for r in rehash_rows], "o-", color="#2563eb", label="HashTable.put (с rehash)")
    ax4.plot(ns, [r["dict_us"] for r in rehash_rows], "s--", color="#6b7280", label="dict[k] = v")
    ax4.set_xscale("log")
    ax4.set_ylim(bottom=0)
    ax4.set_title("Амортизированное время вставки O(1) при росте N")
    ax4.set_xlabel("Число вставленных ключей N (лог. шкала)")
    ax4.set_ylabel("Среднее время на 1 вставку, мкс")
    ax4.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"\nГрафик сохранён: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, default=8, help="номер варианта (по умолчанию 8)")
    ap.add_argument("--no-plot", action="store_true", help="не сохранять PNG с графиками")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    print(f"ЛР 8 — Вариант {args.variant} (seed = {seed})")

    self_check()
    chain_res = chain_length_experiment(seed)
    alpha_rows = run_benchmarks(seed)
    rehash_rows = rehash_scaling_experiment(seed)

    if not args.no_plot:
        out_png = Path(__file__).resolve().parent / f"lab08_graphs_variant{args.variant}.png"
        generate_plots(chain_res, alpha_rows, rehash_rows, out_png)


if __name__ == "__main__":
    main()
