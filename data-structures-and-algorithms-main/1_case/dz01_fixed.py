#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Исправленная версия быстрой сортировки (ДЗ 1, вариант 8).

Исправления по итогам верификации dz01-ai-code.py:
1. Дефект корректности (потеря дубликатов опорного элемента):
   применено трёхпутевое разбиение Дейкстры (< pivot, == pivot, > pivot),
   гарантирующее сохранение мультимножества элементов входа.
2. Дефект производительности O(n^2) и RecursionError на упорядоченных входах:
   - выбор опорного элемента выполняется случайно из текущего подмассива
     [lo, hi] (рандомизация исключает систематический худший случай);
   - реализована хвостовая рекурсия в большую ветвь (рекурсивный вызов
     только для меньшей из двух оставшихся частей), что строго ограничивает
     глубину стека рекурсии величиной <= log2(n) даже в худшем случае.
3. Исходный список data не изменяется (сортируется его копия).
"""
from __future__ import annotations

import random


def _quicksort_3way(
    arr: list[int],
    lo: int,
    hi: int,
    randint_fn,
) -> None:
    """In-place рандомизированная 3-way QuickSort на полуинтервале [lo, hi]."""
    while lo < hi:
        # Случайный выбор опорного элемента из [lo, hi]
        pivot_idx = randint_fn(lo, hi)
        pivot = arr[pivot_idx]

        # Трёхпутевое разбиение Дейкстры (Dutch National Flag):
        # arr[lo..lt-1] < pivot
        # arr[lt..gt]   == pivot
        # arr[gt+1..hi] > pivot
        lt = lo
        i = lo
        gt = hi
        while i <= gt:
            if arr[i] < pivot:
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif arr[i] > pivot:
                arr[i], arr[gt] = arr[gt], arr[i]
                gt -= 1
            else:
                i += 1

        # Хвостовая оптимизация: рекурсивно сортируем только меньшую часть,
        # а большую обрабатываем на следующей итерации цикла while.
        left_size = lt - lo
        right_size = hi - gt
        if left_size < right_size:
            if lo < lt - 1:
                _quicksort_3way(arr, lo, lt - 1, randint_fn)
            lo = gt + 1
        else:
            if gt + 1 < hi:
                _quicksort_3way(arr, gt + 1, hi, randint_fn)
            hi = lt - 1


def quicksort(data: list[int], rng: random.Random | None = None) -> list[int]:
    """Сортирует список целых чисел алгоритмом рандомизированной 3-way QuickSort.

    Исходный список не модифицируется; возвращается новый отсортированный список.
    Ожидаемое время: O(n log n) на всех классах входов (в т.ч. упорядоченных),
    O(n) при всех равных элементах. Глубина стека рекурсии: O(log n) гарантированно.

    Examples
    --------
    >>> quicksort([3, 1, 2, 3])
    [1, 2, 3, 3]
    >>> quicksort([])
    []
    """
    arr = list(data)
    if len(arr) <= 1:
        return arr
    randint_fn = rng.randint if rng is not None else random.randint
    _quicksort_3way(arr, 0, len(arr) - 1, randint_fn)
    return arr


if __name__ == "__main__":
    example = [5, 2, 9, 1, 7, 5, 2]
    print("Input :", example)
    print("Sorted:", quicksort(example))
