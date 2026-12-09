#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4 (КИМ-04). Семантический подбор резюме и вакансий по векторным представлениям (кейс hh.ru).

Студент: Данилов Всеволод Александрович
Группа:  БВТ2503
Вариант: 8 (seed = 30 + 8 = 38)

Скрипт реализует:
  1. Точный линейный скан по косинусной близости (`cosine_similarity`, `exact_top_k`)
     с использованием векторных операций NumPy и отбором k лучших через min-кучу.
  2. LSH-бакетизацию случайными гиперплоскостями (`random_hyperplanes`, `lsh_signature`,
     `lsh_top_k`) и собственную хеш-таблицу с отдельными цепочками (`BucketHashTable`,
     перенесённую по образцу ЛР 8 без использования dict для хранения бакетов).
  3. Четырёхшаговую верификацию (docs/ai-verification.md) в `self_check()`, а также
     проверку точного поиска на эталонных кластерных соответствиях варианта 8
     (`embeddings_ground_truth.json`).
  4. Эксперимент по методике бенчмаркинга (docs/reproducibility.md): прогрев, 5 повторов,
     медиана времени запроса для линейного скана и LSH при m in {2, 4, 6, 8, 12, 16, 20},
     вычисление recall@10, замер масштабируемости по размеру базы N и построение графиков
     `dz04_graphs_variant8.png`.

Запуск:
    python dz04_semantic_matching.py --variant 8
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

Vector = Sequence[float] | np.ndarray

# Параметры эксперимента (КИМ-04 и заготовка ДЗ 4)
K = 10
M_BITS = [2, 4, 6, 8, 12, 16, 20]
REPEATS = 5
BENCH_QUERY_COUNT = 200  # число запросов в серии замеров времени (одинаковое для всех методов)
SCALING_SIZES = [500, 1_000, 2_000, 5_000, 10_000, 20_000]
SCALING_M = 8
SCALING_QUERIES = 100


# ---------------------------------------------------------------------------
# 1. Загрузка данных варианта и проверка manifest.json
# ---------------------------------------------------------------------------


def resolve_data_paths(
    variant: int,
    resumes_arg: str | None = None,
    vacancies_arg: str | None = None,
    gt_arg: str | None = None,
) -> tuple[Path, Path, Path | None]:
    """Определяет пути к CSV-файлам эмбеддингов и JSON-файлу эталонных соответствий."""
    if resumes_arg and vacancies_arg:
        return Path(resumes_arg), Path(vacancies_arg), Path(gt_arg) if gt_arg else None

    repo_root = Path(__file__).resolve().parent.parent
    gen_dir = repo_root / "data" / "generated"
    resumes_path = gen_dir / "embeddings_resumes.csv"
    vacancies_path = gen_dir / "embeddings_vacancies.csv"
    gt_path = gen_dir / "embeddings_ground_truth.json"
    manifest_path = gen_dir / "manifest.json"

    if resumes_path.is_file() and vacancies_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("variant") != variant:
            raise ValueError(
                f"Данные в {gen_dir} относятся к варианту {manifest.get('variant')}, "
                f"а запрошен вариант {variant}"
            )
        if "embeddings" not in manifest.get("sets", []):
            raise ValueError(
                f"В {gen_dir} отсутствует набор 'embeddings'. "
                f"Выполните: python scripts/generate_data.py --variant {variant} --only embeddings"
            )
        return resumes_path, vacancies_path, (gt_path if gt_path.is_file() else None)

    raise FileNotFoundError(
        f"Не найдены данные эмбеддингов варианта {variant} в {gen_dir}. "
        f"Выполните: python scripts/generate_data.py --variant {variant} --only embeddings"
    )


def load_embeddings_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """Читает CSV формата `id,d00,d01,...` и возвращает (список_id, матрица_float64)."""
    ids: list[str] = []
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline().strip()
        if not header.startswith("id,"):
            raise ValueError(f"Некорректный заголовок CSV в {path}: {header!r}")
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            ids.append(parts[0])
            rows.append([float(x) for x in parts[1:]])
    return ids, np.asarray(rows, dtype=np.float64)


def load_ground_truth(path: Path) -> tuple[int, dict[str, set[str]]]:
    """Загружает `embeddings_ground_truth.json`: число кластеров k и словарь релевантных вакансий."""
    data = json.loads(path.read_text(encoding="utf-8"))
    k_clusters = int(data["k"])
    matches = {rid: set(vids) for rid, vids in data["matches"].items()}
    return k_clusters, matches


# ---------------------------------------------------------------------------
# 2. Точный поиск: косинусная близость и линейный скан
# ---------------------------------------------------------------------------


def cosine_similarity(u: Vector, v: Vector) -> float:
    """Косинусная близость ненулевых векторов u и v.

    Сложность: O(d) по времени и O(1) дополнительной памяти, где d — размерность вектора.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.shape != v_arr.shape or u_arr.ndim != 1:
        raise ValueError(f"Несовместимые размерности векторов: {u_arr.shape} и {v_arr.shape}")
    norm_u = float(np.linalg.norm(u_arr))
    norm_v = float(np.linalg.norm(v_arr))
    if norm_u == 0.0 or norm_v == 0.0:
        raise ValueError("Косинусная близость не определена для нулевого вектора")
    return float(np.dot(u_arr, v_arr)) / (norm_u * norm_v)


def exact_top_k(
    query: Vector,
    base: Sequence[Vector] | np.ndarray,
    k: int,
    candidate_indices: Iterable[int] | None = None,
) -> list[int]:
    """Линейный скан: индексы k ближайших к query векторов из base (или из candidate_indices).

    Порядок — по убыванию косинусной близости; при равенстве — меньший индекс.
    Если k больше числа просмотренных векторов — возвращает все просмотренные.
    Сложность по всей базе из N векторов размерности d:
      O(N * d + N * log min(k, N)) по времени и O(min(k, N)) по памяти.
    """
    n_base = len(base)
    if k <= 0 or n_base == 0:
        return []

    q_arr = np.asarray(query, dtype=np.float64)
    indices = range(n_base) if candidate_indices is None else candidate_indices

    # Min-куча размера <= k хранит кортежи (score, -idx): при вытеснении
    # кортеж с меньшим score (а при равном score — с большим idx, т.е. меньшим -idx)
    # уходит первым, поэтому при равенстве близости сохраняется меньший индекс.
    heap: list[tuple[float, int]] = []
    for idx in indices:
        score = cosine_similarity(q_arr, base[idx])
        item = (score, -idx)
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)

    heap.sort(key=lambda pair: (-pair[0], -pair[1]))
    return [-neg_idx for _score, neg_idx in heap]


# ---------------------------------------------------------------------------
# 3. LSH-бакетизация случайными гиперплоскостями + собственная хеш-таблица (ЛР 8)
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> np.ndarray:
    """Генерирует m случайных нормалей гиперплоскостей размерности dim ~ N(0, I)."""
    if m <= 0 or dim <= 0:
        raise ValueError("m и dim должны быть положительными")
    return np.asarray(
        [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)],
        dtype=np.float64,
    )


def lsh_signature(v: Vector, planes: Sequence[Vector] | np.ndarray) -> int:
    """LSH-подпись вектора: целое число из m бит.

    Бит i равен 1, если скалярное произведение <v, planes[i]> >= 0, иначе 0.
    Инвариантна к положительному масштабированию вектора: sig(c * v) == sig(v) при c > 0.
    Сложность: O(m * d).
    """
    v_arr = np.asarray(v, dtype=np.float64)
    p_arr = np.asarray(planes, dtype=np.float64)
    dots = p_arr @ v_arr
    sig = 0
    for i, val in enumerate(dots):
        if val >= 0.0:
            sig |= 1 << i
    return sig


HASH_PRIME = 2_147_483_647  # простое число Мерсенна 2^31 - 1 (без длинной арифметики Python)
KNUTH_MULT = 2_654_435_761  # 32-битная константа мультипликативного хеширования Кнута


class BucketHashTable:
    """Хеш-таблица «подпись -> список индексов векторов», метод отдельных цепочек.

    Собственная реализация по образцу ЛР 8:
      - запрещено использовать встроенные dict/set для хранения бакетов;
      - поддерживаются контроль коэффициента загрузки alpha = n_buckets / n_slots
        и автоматическое рехеширование (_rehash) с удвоением слотов при alpha > max_load_factor.

    Инварианты (проверяются в check_invariants):
      1) каждая запись (signature, indices) находится в слоте _slot_index(signature);
      2) ключи (signature) в таблице уникальны;
      3) число уникальных бакетов равно сумме длин цепочек по всем слотам;
      4) при max_load_factor < inf выполняется load_factor <= max_load_factor.
    """

    def __init__(self, n_slots: int = 1024, max_load_factor: float = 0.75) -> None:
        if n_slots <= 0:
            raise ValueError("n_slots должно быть положительным")
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]
        self._n_buckets = 0
        self._n_vectors = 0
        self._max_load_factor = max_load_factor

    @property
    def n_slots(self) -> int:
        return len(self._slots)

    @property
    def n_buckets(self) -> int:
        return self._n_buckets

    @property
    def n_vectors(self) -> int:
        return self._n_vectors

    @property
    def load_factor(self) -> float:
        return self._n_buckets / len(self._slots)

    def _slot_index(self, signature: int) -> int:
        """Хеш-функция для целочисленной подписи. Сложность: O(1)."""
        # Мультипликативное смешивание по 31-битному модулю равномерно разбрасывает
        # как малые, так и разреженные m-битные LSH-подписи по слотам таблицы.
        mixed = ((signature ^ (signature >> 16)) * KNUTH_MULT) % HASH_PRIME
        return mixed % len(self._slots)

    def _rehash(self) -> None:
        """Удвоить число слотов и перераспределить бакеты. Сложность: O(n_buckets + n_slots)."""
        old_slots = self._slots
        new_n_slots = len(old_slots) * 2
        self._slots = [[] for _ in range(new_n_slots)]
        for chain in old_slots:
            for sig, vec_indices in chain:
                slot = self._slot_index(sig)
                self._slots[slot].append((sig, vec_indices))

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс вектора в бакет его подписи.

        Ожидаемая/амортизированная сложность: O(1 + alpha) = O(1) при alpha <= 0.75.
        """
        slot = self._slot_index(signature)
        chain = self._slots[slot]
        for sig, vec_indices in chain:
            if sig == signature:
                vec_indices.append(index)
                self._n_vectors += 1
                return
        chain.append((signature, [index]))
        self._n_buckets += 1
        self._n_vectors += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, signature: int) -> list[int]:
        """Возвращает список индексов бакета подписи (или [], если бакет отсутствует).

        Ожидаемая сложность: O(1 + alpha) = O(1) при alpha <= 0.75.
        """
        slot = self._slot_index(signature)
        for sig, vec_indices in self._slots[slot]:
            if sig == signature:
                return vec_indices
        return []

    def chain_lengths(self) -> list[int]:
        """Длины цепочек во всех слотах (число различных подписей в слоте)."""
        return [len(chain) for chain in self._slots]

    def bucket_sizes(self) -> list[int]:
        """Размеры всех непустых бакетов (число векторов в каждом бакете)."""
        return [len(vec_indices) for chain in self._slots for _sig, vec_indices in chain]

    def check_invariants(self) -> None:
        """Проверка всех структурных инвариантов хеш-таблицы."""
        seen_sigs: set[int] = set()
        total_buckets = 0
        total_vectors = 0
        for slot_idx, chain in enumerate(self._slots):
            total_buckets += len(chain)
            for sig, vec_indices in chain:
                expected_slot = self._slot_index(sig)
                assert expected_slot == slot_idx, (
                    f"Подпись {sig} оказалась в слоте {slot_idx}, ожидался {expected_slot}"
                )
                assert sig not in seen_sigs, f"Дубликат подписи {sig} в хеш-таблице"
                seen_sigs.add(sig)
                total_vectors += len(vec_indices)
        assert total_buckets == self._n_buckets, (
            f"Сумма длин цепочек {total_buckets} != _n_buckets {self._n_buckets}"
        )
        assert total_vectors == self._n_vectors, (
            f"Сумма размеров бакетов {total_vectors} != _n_vectors {self._n_vectors}"
        )
        assert self.load_factor <= self._max_load_factor + 1e-12, (
            f"Превышен max_load_factor: {self.load_factor:.3f} > {self._max_load_factor}"
        )


def build_lsh_index(
    base: Sequence[Vector] | np.ndarray,
    planes: np.ndarray,
    n_slots: int = 1024,
) -> BucketHashTable:
    """Построение LSH-индекса по базе из N векторов. Сложность: O(N * m * d)."""
    table = BucketHashTable(n_slots=n_slots)
    for j, vec in enumerate(base):
        table.add(lsh_signature(vec, planes), j)
    return table


def lsh_top_k(
    query: Vector,
    base: Sequence[Vector] | np.ndarray,
    k: int,
    planes: Sequence[Vector] | np.ndarray,
    table: BucketHashTable,
) -> list[int]:
    """Приближённый поиск: кандидаты из бакета подписи запроса + точный отбор по ним.

    Если кандидатов меньше k — возвращает всех найденных.
    Сложность запроса: O(m * d + B * d + B * log min(k, B)), где B — размер бакета
    подписи запроса (ожидаемо B << N; при равномерном разбиении B ~ N / 2^m).
    """
    if k <= 0 or len(base) == 0:
        return []
    sig = lsh_signature(query, planes)
    candidates = table.get(sig)
    if not candidates:
        return []
    return exact_top_k(query, base, k, candidate_indices=candidates)


def recall_at_k(exact_ids: Sequence[int], approx_ids: Sequence[int]) -> float:
    """Доля точных top-k ответов, найденных приближённым поиском (0.0 - 1.0)."""
    if not exact_ids:
        return 1.0 if not approx_ids else 0.0
    exact_set = set(exact_ids)
    approx_set = set(approx_ids)
    return len(exact_set & approx_set) / len(exact_set)


# ---------------------------------------------------------------------------
# 4. Эталоны из стандартной библиотеки и верификация (docs/ai-verification.md)
# ---------------------------------------------------------------------------


def _reference_cosine(u: Sequence[float], v: Sequence[float]) -> float:
    """Эталон косинусной близости из стандартной библиотеки (math.fsum + math.sqrt)."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Sequence[float], base: Sequence[Sequence[float]], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — меньший индекс."""
    if k <= 0 or not base:
        return []
    order = sorted(
        range(len(base)),
        key=lambda i: (-_reference_cosine(query, base[i]), i),
    )
    return order[:k]


def self_check() -> None:
    """Четырёхшаговая проверка (шаги 1-3 методики верификации): инварианты, граничные случаи и эталоны."""
    # 1. Косинусная близость: эталонные углы, симметрия и защита от вырожденных входов
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0, abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)
    u_sym = [0.7, -1.3, 2.4, 0.2]
    v_sym = [-0.5, 3.1, 0.8, -1.1]
    assert math.isclose(cosine_similarity(u_sym, v_sym), cosine_similarity(v_sym, u_sym))
    assert math.isclose(cosine_similarity(u_sym, u_sym), 1.0)

    for bad_u, bad_v in [([0.0, 0.0], [1.0, 0.0]), ([1.0], [1.0, 2.0])]:
        try:
            cosine_similarity(bad_u, bad_v)
            raise AssertionError("Ожидалось исключение ValueError")
        except ValueError:
            pass

    # 2. Точный поиск: граничные случаи (пустая база, 1 вектор, k > N, k = 0, равенство близостей)
    assert exact_top_k([1.0, 0.0], [], 5) == []
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 0) == []
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]
    # Равенство косинусных близостей -> приоритет меньшего индекса
    assert exact_top_k([1.0, 0.0], [[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]], 3) == [0, 1, 2]
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [2.0, 2.0], [4.0, -4.0]], 3) == [0, 1, 2]

    # 3. Сверка exact_top_k с эталоном _reference_top_k на 300 случайных входах
    rng = random.Random(0)
    for _ in range(300):
        base = [
            [rng.gauss(0.0, 1.0) for _ in range(6)]
            for _ in range(rng.randint(1, 45))
        ]
        query = [rng.gauss(0.0, 1.0) for _ in range(6)]
        k = rng.randint(1, len(base) + 3)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # 4. LSH-подпись: диапазон, инвариантность к масштабу и противоположность знаков
    planes = random_hyperplanes(8, 5, random.Random(2))
    assert planes.shape == (8, 5)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < (1 << 8)
    assert lsh_signature([3.5 * x for x in vec], planes) == sig
    neg_sig = lsh_signature([-x for x in vec], planes)
    assert (sig ^ neg_sig) == ((1 << 8) - 1)  # для ненулевых скалярных произведений биты инвертируются

    # 5. BucketHashTable против эталонного dict (коллизии при малом n_slots + рехеширование)
    for max_lf in (float("inf"), 0.75):
        table = BucketHashTable(n_slots=8, max_load_factor=max_lf)
        reference: dict[int, list[int]] = {}
        rng_ht = random.Random(1)
        for idx in range(500):
            signature = rng_ht.randrange(128)
            table.add(signature, idx)
            reference.setdefault(signature, []).append(idx)
        table.check_invariants()
        for signature in range(128):
            assert table.get(signature) == reference.get(signature, [])

    # 6. Инварианты выдачи lsh_top_k на небольшом тесте
    small_base = [[rng.gauss(0.0, 1.0) for _ in range(5)] for _ in range(30)]
    small_planes = random_hyperplanes(4, 5, random.Random(3))
    small_table = build_lsh_index(small_base, small_planes, n_slots=16)
    small_table.check_invariants()
    q_test = [rng.gauss(0.0, 1.0) for _ in range(5)]
    approx = lsh_top_k(q_test, small_base, 5, small_planes, small_table)
    assert len(approx) <= 5 and len(approx) == len(set(approx))
    sims_approx = [cosine_similarity(q_test, small_base[i]) for i in approx]
    assert sims_approx == sorted(sims_approx, reverse=True)

    # 7. recall@k: граничные случаи
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    assert recall_at_k([], []) == 1.0

    print(
        "self_check: OK (инварианты косинуса, LSH и BucketHashTable, граничные тесты, "
        "300 сверок exact_top_k и 500 операций хеш-таблицы)"
    )


# ---------------------------------------------------------------------------
# 5. Методика бенчмаркинга и вычислительный эксперимент
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: np.ndarray) -> float:
    """Медиана времени одного запроса (в секундах) по REPEATS прогонам с прогревом."""
    fn(queries[0])  # прогревочный запуск — не учитывается
    times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def bench_once(fn) -> float:
    """Медиана времени выполнения операции fn() с 1 прогревом."""
    fn()
    times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def loglog_slope(xs: Sequence[int], ys: Sequence[float]) -> float:
    """Наклон линейной регрессии log(y) = k * log(x) + b."""
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    k, _ = np.polyfit(lx, ly, 1)
    return float(k)


def verify_exact_against_ground_truth(
    resume_ids: list[str],
    resumes: np.ndarray,
    vacancy_ids: list[str],
    vacancies: np.ndarray,
    gt_matches: dict[str, set[str]],
) -> tuple[list[list[int]], float, float]:
    """Вычисляет точный top-K для всех резюме и сверяет попадание в истинные кластеры."""
    exact_answers: list[list[int]] = []
    precisions: list[float] = []
    top1_hits = 0

    for i, rid in enumerate(resume_ids):
        top_ids = exact_top_k(resumes[i], vacancies, K)
        exact_answers.append(top_ids)
        rel_set = gt_matches[rid]
        hits = sum(1 for vid_idx in top_ids if vacancy_ids[vid_idx] in rel_set)
        precisions.append(hits / len(top_ids))
        if top_ids and vacancy_ids[top_ids[0]] in rel_set:
            top1_hits += 1

    return exact_answers, statistics.fmean(precisions), top1_hits / len(resume_ids)


def run_scaling_experiment(dim: int, seed: int) -> dict[str, object]:
    """Замер масштабирования точного линейного скана и LSH (m=8) по размеру базы N."""
    rng_np = np.random.default_rng(seed + 1000)
    rng_py = random.Random(seed + 1000)
    max_n = SCALING_SIZES[-1]

    centers = rng_np.uniform(-10.0, 10.0, size=(8, dim))
    v_clusters = rng_np.integers(0, 8, size=max_n)
    all_vacancies = centers[v_clusters] + rng_np.normal(0.0, 0.6, size=(max_n, dim))
    q_clusters = rng_np.integers(0, 8, size=SCALING_QUERIES)
    queries = centers[q_clusters] + rng_np.normal(0.0, 0.6, size=(SCALING_QUERIES, dim))
    planes = random_hyperplanes(SCALING_M, dim, rng_py)

    t_exact_ms: list[float] = []
    t_lsh_ms: list[float] = []
    avg_cands_list: list[float] = []

    print(f"\n=== МАСШТАБИРОВАНИЕ ПО РАЗМЕРУ БАЗЫ N (d={dim}, m={SCALING_M}, queries={SCALING_QUERIES}) ===")
    print(f"{'N':>8} {'Exact (мс/запр)':>16} {'LSH m=8 (мс/запр)':>18} {'Ускорение':>11} {'Ср. бакет':>11}")
    print("-" * 68)

    for n in SCALING_SIZES:
        sub_vac = all_vacancies[:n]
        table = build_lsh_index(sub_vac, planes, n_slots=1024)
        te = bench_per_query(lambda q, b=sub_vac: exact_top_k(q, b, K), queries) * 1e3
        tl = bench_per_query(
            lambda q, b=sub_vac, tbl=table: lsh_top_k(q, b, K, planes, tbl),
            queries,
        ) * 1e3
        cands = [len(table.get(lsh_signature(q, planes))) for q in queries]
        avg_c = statistics.fmean(cands)
        t_exact_ms.append(te)
        t_lsh_ms.append(tl)
        avg_cands_list.append(avg_c)
        print(f"{n:>8} {te:>16.3f} {tl:>18.3f} {te / tl:>10.2f}x {avg_c:>11.1f}")

    slope_exact = loglog_slope(SCALING_SIZES, t_exact_ms)
    slope_lsh = loglog_slope(SCALING_SIZES, t_lsh_ms)
    print(f"Log-log наклон: точный скан k = {slope_exact:.3f}, LSH (m={SCALING_M}) k = {slope_lsh:.3f}")

    return {
        "sizes": SCALING_SIZES,
        "t_exact_ms": t_exact_ms,
        "t_lsh_ms": t_lsh_ms,
        "avg_cands": avg_cands_list,
        "slope_exact": slope_exact,
        "slope_lsh": slope_lsh,
    }


def plot_results(
    results_m: list[dict[str, float]],
    t_exact_ms: float,
    scaling_data: dict[str, object],
    n_vacancies: int,
    dim: int,
    variant: int,
    seed: int,
) -> Path:
    """Строит сводный 4-панельный рисунок результатов ДЗ 4 и сохраняет PNG."""
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.35})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=150)

    ms = [int(r["m"]) for r in results_m]
    t_lsh_ms = [r["t_query_ms"] for r in results_m]
    recalls_pct = [r["recall_at_k"] * 100.0 for r in results_m]
    avg_cands = [r["avg_cands"] for r in results_m]
    speedups = [r["speedup"] for r in results_m]
    incomplete_pct = [r["incomplete_pct"] for r in results_m]
    empty_pct = [r["empty_pct"] for r in results_m]

    # Панель 1: Кривая «время запроса — полнота (recall@K)»
    ax1 = axes[0, 0]
    ax1.plot(t_lsh_ms, recalls_pct, "o-", color="#1f77b4", lw=2.2, markersize=7, label="LSH (собственная BucketHashTable)")
    ax1.scatter([t_exact_ms], [100.0], color="#d62728", s=95, zorder=5, marker="*", label=f"Точный скан ({t_exact_ms:.2f} мс, 100%)")
    ax1.axhline(100.0, color="#d62728", linestyle="--", lw=1.1, alpha=0.6)
    offsets = [(6, -12), (6, -12), (8, -10), (-26, 7), (7, -2), (7, -4), (6, -12)]
    for r, off in zip(results_m, offsets):
        ax1.annotate(
            f"m={int(r['m'])}",
            xy=(r["t_query_ms"], r["recall_at_k"] * 100.0),
            xytext=off,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_title(f"1. Компромисс «время запроса — полнота (recall@{K})»\n(вариант {variant}, N={n_vacancies} вакансий, d={dim})", fontweight="bold")
    ax1.set_xlabel("Медианное время одного запроса, мс")
    ax1.set_ylabel(f"recall@{K}, %")
    ax1.set_ylim(48, 105)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Панель 2: Размер бакета и кратность ускорения от числа гиперплоскостей m
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    l1 = ax2.plot(ms, avg_cands, "s-", color="#2ca02c", lw=2.2, label="Средний размер бакета |B| (кандидатов)")
    l2 = ax2_r.plot(ms, speedups, "^--", color="#ff7f0e", lw=2.2, label="Ускорение (t_exact / t_lsh)")
    ax2.set_title("2. Влияние числа гиперплоскостей m\nна число кандидатов и ускорение", fontweight="bold")
    ax2.set_xlabel("Число гиперплоскостей (бит подписи) m")
    ax2.set_ylabel("Среднее число кандидатов в бакете", color="#2ca02c")
    ax2_r.set_ylabel("Кратность ускорения, x", color="#ff7f0e")
    ax2.set_xticks(ms)
    ax2_r.grid(False)
    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax2.legend(lines, labels, fontsize=8.3, loc="center right")

    # Панель 3: Деградация полноты при больших m — доля неполных (<K) и пустых бакетов
    ax3 = axes[1, 0]
    ax3.plot(ms, recalls_pct, "o-", color="#1f77b4", lw=2.2, label=f"recall@{K}, %")
    ax3.plot(ms, incomplete_pct, "s--", color="#9467bd", lw=2.0, label=f"Запросы с |B| < {K}, %")
    ax3.plot(ms, empty_pct, "d:", color="#d62728", lw=2.0, label="Запросы с пустым бакетом (|B|=0), %")
    ax3.set_title(f"3. Зависимость полноты и разреженности бакетов от m\n(2000 резюме, 8 кластеров-профессий)", fontweight="bold")
    ax3.set_xlabel("Число гиперплоскостей m")
    ax3.set_ylabel("Доля, %")
    ax3.set_xticks(ms)
    ax3.set_ylim(-4, 105)
    ax3.legend(fontsize=8.3, loc="center left")

    # Панель 4: Масштабируемость по размеру базы N (log-log)
    ax4 = axes[1, 1]
    sizes = scaling_data["sizes"]  # type: ignore[assignment]
    sc_ex = scaling_data["t_exact_ms"]  # type: ignore[assignment]
    sc_lsh = scaling_data["t_lsh_ms"]  # type: ignore[assignment]
    k_ex = scaling_data["slope_exact"]
    k_lsh = scaling_data["slope_lsh"]
    ax4.loglog(sizes, sc_ex, "o-", color="#d62728", lw=2.2, label=f"Точный скан O(N·d), наклон k={k_ex:.2f}")
    ax4.loglog(sizes, sc_lsh, "s-", color="#1f77b4", lw=2.2, label=f"LSH m={SCALING_M} (BucketHashTable), наклон k={k_lsh:.2f}")
    ref_lin = [sc_ex[0] * (n / sizes[0]) for n in sizes]  # type: ignore[index]
    ax4.loglog(sizes, ref_lin, "--", color="gray", lw=1.4, label="Эталон O(N) (k=1.00)")
    ax4.set_title(f"4. Масштабирование времени запроса от размера базы N\n(log-log, медиана {REPEATS} прогонов)", fontweight="bold")
    ax4.set_xlabel("Размер базы вакансий N")
    ax4.set_ylabel("Время одного запроса, мс")
    ax4.grid(True, which="both", alpha=0.35)
    ax4.legend(fontsize=8.3, loc="upper left")

    fig.suptitle(
        f"ДЗ 4 (КИМ-04). Семантический подбор резюме и вакансий (hh.ru) — Вариант {variant} (seed={seed})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()

    out_path = Path(__file__).resolve().with_name(f"dz04_graphs_variant{variant}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nГрафики сохранены: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# 6. Основной сценарий эксперимента
# ---------------------------------------------------------------------------


def run_experiment(
    variant: int,
    seed: int,
    resumes_path: Path,
    vacancies_path: Path,
    gt_path: Path | None,
) -> None:
    resume_ids, resumes = load_embeddings_csv(resumes_path)
    vacancy_ids, vacancies = load_embeddings_csv(vacancies_path)
    dim = resumes.shape[1]

    print(f"\n=== ДАННЫЕ ВАРИАНТА {variant} (seed={seed}) ===")
    print(f"Резюме:  {len(resumes)} векторов, размерность d = {dim} ({resumes_path.name})")
    print(f"Вакансии: {len(vacancies)} векторов, размерность d = {dim} ({vacancies_path.name})")

    if gt_path is not None and gt_path.is_file():
        k_clusters, gt_matches = load_ground_truth(gt_path)
        cluster_sizes = [len(v) for v in gt_matches.values()]
        print(
            f"Эталон соответствий ({gt_path.name}): кластеров k={k_clusters}, "
            f"вакансий в кластере резюме: min={min(cluster_sizes)}, max={max(cluster_sizes)}, "
            f"среднее={statistics.fmean(cluster_sizes):.1f}"
        )
        exact_answers, gt_prec, top1_acc = verify_exact_against_ground_truth(
            resume_ids, resumes, vacancy_ids, vacancies, gt_matches
        )
        print(
            f"Верификация точного поиска (top-{K}) по эталону кластеров: "
            f"Precision@{K} = {gt_prec:.4f} ({gt_prec * 100:.2f}%), "
            f"Top-1 точность = {top1_acc:.4f} ({top1_acc * 100:.2f}%)"
        )
    else:
        exact_answers = [exact_top_k(q, vacancies, K) for q in resumes]

    # Фиксированный набор запросов для честного бенчмарка (docs/reproducibility.md)
    bench_queries = resumes[:BENCH_QUERY_COUNT]
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), bench_queries)
    t_exact_ms = t_exact * 1e3

    print(
        f"\n=== СРАВНЕНИЕ ТОЧНОГО ПОИСКА И LSH (прогрев=1, REPEATS={REPEATS}, "
        f"запросы бенчмарка={len(bench_queries)}, recall@{K} по всем {len(resumes)} резюме) ==="
    )
    print(f"Линейный скан: t = {t_exact_ms:7.3f} мс/запрос | recall@{K} = 1.0000 | ср. кандидатов = {len(vacancies):.1f}")

    # Единое семейство вложенных гиперплоскостей planes_all[:m] позволяет чисто наблюдать
    # влияние добавления каждой следующей гиперплоскости на размер бакета и полноту.
    rng_planes = random.Random(seed)
    planes_all = random_hyperplanes(max(M_BITS), dim, rng_planes)

    print(
        f"\n{'m':>3} {'Бакеты':>7} {'Слоты':>6} {'alpha':>7} {'MaxЦеп':>7} "
        f"{'t_build(мс)':>11} {'t_запр(мс)':>10} {'Ускор.':>8} "
        f"{'Ср.бакет':>9} {'|B|<K(%)':>9} {'|B|=0(%)':>9} {f'recall@{K}':>10}"
    )
    print("-" * 108)

    results_m: list[dict[str, float]] = []
    for m in M_BITS:
        planes = planes_all[:m]
        t_build_ms = bench_once(lambda pl=planes: build_lsh_index(vacancies, pl, n_slots=1024)) * 1e3
        table = build_lsh_index(vacancies, planes, n_slots=1024)
        table.check_invariants()

        t_lsh_ms = bench_per_query(
            lambda q, pl=planes, tbl=table: lsh_top_k(q, vacancies, K, pl, tbl),
            bench_queries,
        ) * 1e3

        recalls: list[float] = []
        cand_counts: list[int] = []
        for i, q in enumerate(resumes):
            sig = lsh_signature(q, planes)
            cands = table.get(sig)
            cand_counts.append(len(cands))
            approx = exact_top_k(q, vacancies, K, candidate_indices=cands) if cands else []
            recalls.append(recall_at_k(exact_answers[i], approx))

        mean_recall = statistics.fmean(recalls)
        avg_cands = statistics.fmean(cand_counts)
        incomplete_pct = sum(1 for c in cand_counts if c < K) / len(cand_counts) * 100.0
        empty_pct = sum(1 for c in cand_counts if c == 0) / len(cand_counts) * 100.0
        speedup = t_exact_ms / t_lsh_ms
        max_chain = max(table.chain_lengths())

        print(
            f"{m:>3} {table.n_buckets:>7} {table.n_slots:>6} {table.load_factor:>7.3f} {max_chain:>7} "
            f"{t_build_ms:>11.2f} {t_lsh_ms:>10.3f} {speedup:>7.2f}x "
            f"{avg_cands:>9.1f} {incomplete_pct:>8.2f}% {empty_pct:>8.2f}% {mean_recall:>10.4f}"
        )

        results_m.append(
            {
                "m": float(m),
                "n_buckets": float(table.n_buckets),
                "n_slots": float(table.n_slots),
                "load_factor": table.load_factor,
                "max_chain": float(max_chain),
                "t_build_ms": t_build_ms,
                "t_query_ms": t_lsh_ms,
                "speedup": speedup,
                "avg_cands": avg_cands,
                "incomplete_pct": incomplete_pct,
                "empty_pct": empty_pct,
                "recall_at_k": mean_recall,
            }
        )

    scaling_data = run_scaling_experiment(dim=dim, seed=seed)
    plot_results(
        results_m=results_m,
        t_exact_ms=t_exact_ms,
        scaling_data=scaling_data,
        n_vacancies=len(vacancies),
        dim=dim,
        variant=variant,
        seed=seed,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, default=8, help="номер варианта (по умолчанию 8)")
    ap.add_argument("--resumes", help="путь к CSV резюме (embeddings_resumes.csv)")
    ap.add_argument("--vacancies", help="путь к CSV вакансий (embeddings_vacancies.csv)")
    ap.add_argument("--ground-truth", help="путь к JSON эталона (embeddings_ground_truth.json)")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    np.random.seed(seed)

    self_check()
    res_path, vac_path, gt_path = resolve_data_paths(
        args.variant, args.resumes, args.vacancies, args.ground_truth
    )
    run_experiment(args.variant, seed, res_path, vac_path, gt_path)


if __name__ == "__main__":
    main()
