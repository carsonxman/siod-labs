#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 2 (КИМ-02). Эксперимент: высота BST и деградация операций.

Студент: Данилов Всеволод Александрович
Группа:  БВТ2503
Вариант: 8 (seed = 30 + 8 = 38)

Скрипт подключает реализацию BST из ЛР 5 (lab05/lab05_bst.py), реализует
итеративные измерительные функции (без риска RecursionError на вырожденных
деревьях до n = 10^4), выполняет верификацию по методике docs/ai-verification.md,
проводит серию замеров высоты, средней глубины узла и времени поиска на
случайном и упорядоченном потоках ключей, а также строит графики
dz02_graphs_variant8.png.

Запуск:
    python dz02_bst_height.py --variant 8
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# 0. Подключение класса BST и узла Node из ЛР 5
# ---------------------------------------------------------------------------

LAB05_DIR = Path(__file__).resolve().parent.parent / "lab05"
if LAB05_DIR.is_dir() and str(LAB05_DIR) not in sys.path:
    sys.path.insert(0, str(LAB05_DIR))

try:
    from lab05_bst import BST, Node  # type: ignore[import-not-found]

    BST_SOURCE = "lab05/lab05_bst.py"
except ImportError:
    BST_SOURCE = "embedded_fallback"

    class Node:  # type: ignore[no-redef]
        """Узел BST: ключ и ссылки на левое и правое поддеревья."""

        __slots__ = ("key", "left", "right")

        def __init__(self, key: int) -> None:
            self.key: int = key
            self.left: Optional[Node] = None
            self.right: Optional[Node] = None

    class BST:  # type: ignore[no-redef]
        """Минимальный итеративный BST для автономного запуска."""

        def __init__(self) -> None:
            self.root: Optional[Node] = None

        def insert(self, key: int) -> None:
            if self.root is None:
                self.root = Node(key)
                return
            curr = self.root
            while True:
                if key < curr.key:
                    if curr.left is None:
                        curr.left = Node(key)
                        return
                    curr = curr.left
                elif key > curr.key:
                    if curr.right is None:
                        curr.right = Node(key)
                        return
                    curr = curr.right
                else:
                    return


# ---------------------------------------------------------------------------
# 1. Итеративная вставка и построение BST
#    На упорядоченном потоке дерево вырождается в цепочку глубиной до 10^4,
#    поэтому вставка и все измерительные обходы строго итеративные.
# ---------------------------------------------------------------------------


def insert_iter(root: Optional[Node], key: int) -> Node:
    """Итеративная вставка ключа в BST; возвращает корень дерева.

    Дубликаты игнорируются (в соответствии с инвариантом BST из ЛР 5).
    """
    if root is None:
        return Node(key)

    curr = root
    while True:
        if key < curr.key:
            if curr.left is None:
                curr.left = Node(key)
                return root
            curr = curr.left
        elif key > curr.key:
            if curr.right is None:
                curr.right = Node(key)
                return root
            curr = curr.right
        else:
            return root


def build_bst(keys: list[int]) -> Optional[Node]:
    """Строит BST последовательной итеративной вставкой через класс BST из ЛР 5."""
    tree = BST()
    for key in keys:
        tree.insert(key)
    return tree.root


# ---------------------------------------------------------------------------
# 2. Измеряемые величины: высота, сумма глубин, число узлов, средняя глубина
# ---------------------------------------------------------------------------


def tree_height(root: Optional[Node]) -> int:
    """Высота дерева: число рёбер на самом длинном пути от корня до листа.

    Пустое дерево: -1; один узел: 0. Итеративно (BFS по уровням).
    """
    if root is None:
        return -1

    queue: deque[tuple[Node, int]] = deque([(root, 0)])
    max_depth = 0
    while queue:
        node, depth = queue.popleft()
        if depth > max_depth:
            max_depth = depth
        if node.left is not None:
            queue.append((node.left, depth + 1))
        if node.right is not None:
            queue.append((node.right, depth + 1))
    return max_depth


def sum_depths(root: Optional[Node]) -> int:
    """Сумма глубин всех узлов (глубина корня — 0). Итеративно."""
    if root is None:
        return 0

    total = 0
    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        total += depth
        if node.left is not None:
            stack.append((node.left, depth + 1))
        if node.right is not None:
            stack.append((node.right, depth + 1))
    return total


def count_nodes(root: Optional[Node]) -> int:
    """Число узлов дерева. Итеративно."""
    if root is None:
        return 0

    count = 0
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        count += 1
        if node.left is not None:
            stack.append(node.left)
        if node.right is not None:
            stack.append(node.right)
    return count


def avg_depth(root: Optional[Node]) -> float:
    """Средняя глубина узла: sum_depths / count_nodes (0.0 для пустого дерева)."""
    total_nodes = count_nodes(root)
    if total_nodes == 0:
        return 0.0
    return sum_depths(root) / total_nodes


def inorder_keys(root: Optional[Node]) -> list[int]:
    """Ключи in-order-обхода (итеративно, с явным стеком) — для верификации."""
    res: list[int] = []
    stack: list[Node] = []
    curr = root
    while curr is not None or stack:
        while curr is not None:
            stack.append(curr)
            curr = curr.left
        curr = stack.pop()
        res.append(curr.key)
        curr = curr.right
    return res


# ---------------------------------------------------------------------------
# 3. Верификация (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Верификация измерительных функций, инварианта BST и отсутствия RecursionError."""
    print(f"Источник класса BST: {BST_SOURCE}")

    # 1. Граничные деревья: пустое и один узел
    assert tree_height(None) == -1
    assert sum_depths(None) == 0
    assert count_nodes(None) == 0
    assert avg_depth(None) == 0.0
    assert inorder_keys(None) == []

    single = build_bst([42])
    assert tree_height(single) == 0
    assert sum_depths(single) == 0
    assert count_nodes(single) == 1
    assert avg_depth(single) == 0.0
    assert inorder_keys(single) == [42]

    # Дубликаты игнорируются
    dup_root = insert_iter(build_bst([42]), 42)
    assert count_nodes(dup_root) == 1
    assert tree_height(dup_root) == 0

    # 2. Типовые малые деревья: [2, 1, 3] (h=1) и [4, 2, 6, 1, 3, 5, 7] (h=2)
    small = build_bst([2, 1, 3])
    assert tree_height(small) == 1
    assert count_nodes(small) == 3
    assert sum_depths(small) == 2  # 0 (корень) + 1 + 1
    assert math.isclose(avg_depth(small), 2 / 3)
    assert inorder_keys(small) == [1, 2, 3]

    canon = build_bst([4, 2, 6, 1, 3, 5, 7])
    assert tree_height(canon) == 2
    assert count_nodes(canon) == 7
    assert sum_depths(canon) == 10  # 0 + 2*1 + 4*2
    assert math.isclose(avg_depth(canon), 10 / 7)
    assert inorder_keys(canon) == [1, 2, 3, 4, 5, 6, 7]

    # 3. Вырожденные деревья: возрастающий и убывающий потоки, включая n > recursionlimit
    for n_deg in (100, 2_000):
        asc_root = build_bst(list(range(1, n_deg + 1)))
        assert tree_height(asc_root) == n_deg - 1
        assert count_nodes(asc_root) == n_deg
        assert sum_depths(asc_root) == n_deg * (n_deg - 1) // 2
        assert math.isclose(avg_depth(asc_root), (n_deg - 1) / 2)
        assert inorder_keys(asc_root) == list(range(1, n_deg + 1))

        desc_root = build_bst(list(range(n_deg, 0, -1)))
        assert tree_height(desc_root) == n_deg - 1
        assert math.isclose(avg_depth(desc_root), (n_deg - 1) / 2)
        assert inorder_keys(desc_root) == list(range(1, n_deg + 1))

    # 4. Сверка с эталоном sorted() и эквивалентности build_bst / insert_iter
    rng = random.Random(0)
    for _ in range(250):
        keys = rng.sample(range(-1000, 1000), rng.randint(1, 60))
        root_cls = build_bst(keys)
        root_fn: Optional[Node] = None
        for k in keys:
            root_fn = insert_iter(root_fn, k)

        expected = sorted(keys)
        assert inorder_keys(root_cls) == expected
        assert inorder_keys(root_fn) == expected
        assert count_nodes(root_cls) == len(keys)
        assert tree_height(root_cls) == tree_height(root_fn)
        assert sum_depths(root_cls) == sum_depths(root_fn)

    print("self_check: OK (все граничные, вырожденные и 250 случайных проверок пройдены)")


# ---------------------------------------------------------------------------
# 4. Эксперимент и бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [100, 300, 1_000, 3_000, 10_000]  # геометрический шаг (~3x), n до 10^4
REPEATS = 5
QUERIES = 1_000


def random_keys(n: int, rng: random.Random) -> list[int]:
    """n уникальных случайных ключей (детерминированно по seed варианта)."""
    return rng.sample(range(10 * n), n)


def ordered_keys(n: int) -> list[int]:
    """n упорядоченных ключей 1..n — худший поток вставок для обычного BST."""
    return list(range(1, n + 1))


def bench_search(root: Optional[Node], queries: list[int]) -> float:
    """Медиана времени поиска всех ключей queries по REPEATS запускам с 1 прогревом."""

    def run() -> None:
        for q in queries:
            node = root
            while node is not None and node.key != q:
                node = node.left if q < node.key else node.right

    run()  # прогрев — не учитывается
    times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def loglog_slope(xs: list[int], ys: list[float]) -> float:
    """Наклон регрессионной прямой в координатах (ln x, ln y)."""
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    k, _ = np.polyfit(lx, ly, 1)
    return float(k)


def plot_results(
    sizes: list[int],
    h_rand: list[int],
    d_rand: list[float],
    h_ord: list[int],
    d_ord: list[float],
    t_rand: list[float],
    t_ord: list[float],
    variant: int,
    seed: int,
) -> Path:
    """Строит сводный рисунок из 4 панелей и сохраняет PNG рядом со скриптом."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.35})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=150)

    log2_n = [math.log2(n) for n in sizes]
    avl_bound = [1.44 * math.log2(n) for n in sizes]
    exp_d_rand = [2.0 * math.log(n) - 2.8456 for n in sizes]
    exp_h_rand = [4.311 * math.log(n) for n in sizes]
    ord_d_theory = [(n - 1) / 2.0 for n in sizes]

    # Панель 1: Высота h(n) для обоих потоков на фоне log2(n), 1.44*log2(n) и n
    ax1 = axes[0, 0]
    ax1.loglog(sizes, h_ord, "s-", color="#d62728", linewidth=2.2, markersize=6, label="Упорядоченный BST: h = n - 1")
    ax1.loglog(sizes, sizes, "--", color="#ff7f0e", linewidth=1.4, label="Опорная кривая n")
    ax1.loglog(sizes, h_rand, "o-", color="#1f77b4", linewidth=2.2, markersize=6, label="Случайный BST: h(n)")
    ax1.loglog(sizes, avl_bound, ":", color="#2ca02c", linewidth=1.8, label="Гарантия AVL: 1.44·log₂(n)")
    ax1.loglog(sizes, log2_n, "-.", color="gray", linewidth=1.5, label="Опорная кривая log₂(n)")
    ax1.set_title("1. Высота дерева h(n): случайный vs упорядоченный поток\n(логарифмические оси)", fontweight="bold")
    ax1.set_xlabel("Число узлов n")
    ax1.set_ylabel("Высота дерева h (рёбер)")
    ax1.grid(True, which="both", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Панель 2: Средняя глубина узла d(n) для обоих потоков на фоне log2(n) и n
    ax2 = axes[0, 1]
    ax2.loglog(sizes, d_ord, "s-", color="#d62728", linewidth=2.2, markersize=6, label="Упорядоченный BST: d = (n - 1)/2")
    ax2.loglog(sizes, sizes, "--", color="#ff7f0e", linewidth=1.4, label="Опорная кривая n")
    ax2.loglog(sizes, d_rand, "o-", color="#9467bd", linewidth=2.2, markersize=6, label="Случайный BST: d(n)")
    ax2.loglog(sizes, exp_d_rand, ":", color="#8c564b", linewidth=1.8, label="Теор. ожидание: 2·ln(n) - 2.85")
    ax2.loglog(sizes, log2_n, "-.", color="gray", linewidth=1.5, label="Опорная кривая log₂(n)")
    ax2.set_title("2. Средняя глубина узла d(n): случайный vs упорядоченный\n(логарифмические оси)", fontweight="bold")
    ax2.set_xlabel("Число узлов n")
    ax2.set_ylabel("Средняя глубина узла d")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="upper left")

    # Панель 3: Детализация случайного BST в линейных осях от log2(n)
    ax3 = axes[1, 0]
    ax3.plot(log2_n, h_rand, "o-", color="#1f77b4", linewidth=2.2, markersize=6, label="h_случ(n) (наблюдение)")
    ax3.plot(log2_n, exp_h_rand, "--", color="#1f77b4", alpha=0.65, linewidth=1.5, label="Асимптотика Рида: 4.311·ln(n) ≈ 2.99·log₂(n)")
    ax3.plot(log2_n, d_rand, "s-", color="#9467bd", linewidth=2.2, markersize=6, label="d_случ(n) (наблюдение)")
    ax3.plot(log2_n, exp_d_rand, "--", color="#9467bd", alpha=0.65, linewidth=1.5, label="Теор. d_случ: 2·ln(n) - 2.85")
    ax3.plot(log2_n, avl_bound, ":", color="#2ca02c", linewidth=2.0, label="Верхняя граница AVL: 1.44·log₂(n)")
    ax3.plot(log2_n, log2_n, "-.", color="gray", linewidth=1.4, label="Идеальное дерево: log₂(n)")
    ax3.set_title("3. Случайный BST против log₂(n) и гарантии AVL\n(линейные оси — проверка логарифмического роста)", fontweight="bold")
    ax3.set_xlabel("log₂(n)")
    ax3.set_ylabel("Высота / средняя глубина")
    ax3.legend(fontsize=8.2, loc="upper left")

    # Панель 4: Деградация времени поиска bench_search (1000 запросов)
    ax4 = axes[1, 1]
    slope_ord = loglog_slope(sizes, t_ord)
    slope_rand = loglog_slope(sizes, t_rand)
    ax4.loglog(sizes, t_ord, "s-", color="#d62728", linewidth=2.2, markersize=6,
               label=f"Вырожденный BST (k={slope_ord:.2f}, O(n))")
    ax4.loglog(sizes, t_rand, "o-", color="#1f77b4", linewidth=2.2, markersize=6,
               label=f"Случайный BST (k={slope_rand:.2f}, O(log n))")
    # Опорная прямая O(n) от первой точки вырожденного BST
    ref_y = [t_ord[0] * (n / sizes[0]) for n in sizes]
    ax4.loglog(sizes, ref_y, "--", color="gray", linewidth=1.3, label="Эталон наклона O(n) (k=1.00)")
    ax4.set_title(f"4. Деградация времени {QUERIES} поисков (медиана {REPEATS} запусков)\n"
                  f"При n={sizes[-1]:,}: замедление в {t_ord[-1] / t_rand[-1]:.1f}x", fontweight="bold")
    ax4.set_xlabel("Число узлов n")
    ax4.set_ylabel(f"Время {QUERIES} поисков, с")
    ax4.grid(True, which="both", alpha=0.35)
    ax4.legend(fontsize=8.5, loc="upper left")

    # Убрать лишнюю неиспользуемую ссылку на ord_d_theory
    _ = ord_d_theory

    fig.suptitle(
        f"ДЗ 2 (КИМ-02). Высота BST и деградация операций — Вариант {variant} (seed={seed})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()

    out_path = Path(__file__).resolve().with_name(f"dz02_graphs_variant{variant}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nГрафики сохранены: {out_path}")
    return out_path


def run_experiment(variant: int, seed: int) -> None:
    """Проводит замеры высоты, средней глубины и времени поиска и строит графики."""
    rng = random.Random(seed)

    print(f"\n=== ЭКСПЕРИМЕНТ ДЗ 2 (Вариант {variant}, seed = {seed}) ===")
    print(f"Python {sys.version.split()[0]}, recursionlimit = {sys.getrecursionlimit()}")
    print(f"SIZES = {SIZES}, QUERIES = {QUERIES}, REPEATS = {REPEATS} (медиана)\n")

    header = (
        f"{'n':>7} {'h_случ':>8} {'d_случ':>8} {'h_упор':>8} {'d_упор':>8} "
        f"{'log2(n)':>8} {'1.44lg':>8} {'t_случ,с':>10} {'t_упор,с':>10} {'замедл.':>8}"
    )
    print(header)
    print("-" * len(header))

    h_rand_list: list[int] = []
    d_rand_list: list[float] = []
    h_ord_list: list[int] = []
    d_ord_list: list[float] = []
    t_rand_list: list[float] = []
    t_ord_list: list[float] = []

    for n in SIZES:
        keys_rand = random_keys(n, rng)
        keys_ord = ordered_keys(n)
        # Одинаковые запросы из диапазона [1, n] для честного сравнения обоих деревьев
        queries = [rng.randint(1, n) for _ in range(QUERIES)]

        root_rand = build_bst(keys_rand)
        root_ord = build_bst(keys_ord)

        hr = tree_height(root_rand)
        dr = avg_depth(root_rand)
        ho = tree_height(root_ord)
        do = avg_depth(root_ord)
        lg2 = math.log2(n)
        avl = 1.44 * lg2

        tr = bench_search(root_rand, queries)
        to = bench_search(root_ord, queries)
        slowdown = to / tr if tr > 0 else 0.0

        h_rand_list.append(hr)
        d_rand_list.append(dr)
        h_ord_list.append(ho)
        d_ord_list.append(do)
        t_rand_list.append(tr)
        t_ord_list.append(to)

        print(
            f"{n:>7} {hr:>8} {dr:>8.2f} {ho:>8} {do:>8.1f} "
            f"{lg2:>8.2f} {avl:>8.2f} {tr:>10.6f} {to:>10.6f} {slowdown:>7.1f}x"
        )

    slope_t_rand = loglog_slope(SIZES, t_rand_list)
    slope_t_ord = loglog_slope(SIZES, t_ord_list)
    slope_h_ord = loglog_slope(SIZES, [float(h) for h in h_ord_list])
    print(
        f"\nLog-log наклоны: h_упор k = {slope_h_ord:.4f}, "
        f"t_упор k = {slope_t_ord:.4f}, t_случ k = {slope_t_rand:.4f}"
    )

    plot_results(
        SIZES,
        h_rand_list,
        d_rand_list,
        h_ord_list,
        d_ord_list,
        t_rand_list,
        t_ord_list,
        variant,
        seed,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, default=8, help="номер варианта (по умолчанию 8)")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    np.random.seed(seed)

    self_check()
    run_experiment(args.variant, seed)


if __name__ == "__main__":
    main()
