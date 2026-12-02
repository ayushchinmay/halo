"""Coding post-training tasks: eight mechanisms, four variants each.

These are deliberately different repositories and prompts from `coding_eval.tasks`; the
eval suite's modules, function names and fixtures do not appear here.
"""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class CodingCase:
    id: str
    domain: str
    prompt: str
    files: dict[str, str]
    solution: dict[str, str]
    hidden: dict[str, str]
    variant: int


def _matrix(variant: int) -> CodingCase:
    module = ("matrix_ops", "linalg", "grid", "matrix_tools")[variant]
    func = ("trace", "diag_sum", "main_diagonal", "diag_total")[variant]
    values = [
        "[[1, 2], [3, 4]]",
        "[[2, 0, 1], [3, 5, 7], [4, 8, 9]]",
        "[[-1, 2, 3], [4, -5, 6], [7, 8, -9]]",
        "[[10, 1, 2, 3], [4, 11, 5, 6], [7, 8, 12, 9], [1, 2, 3, 13]]",
    ][variant]
    files = {
        f"{module}.py": (
            f"def {func}(matrix):\n"
            "    total = 0\n"
            "    n = len(matrix)\n"
            "    for i in range(n):\n"
            "        total += matrix[i][n - 1 - i]\n"
            "    return total\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class TracePublic(unittest.TestCase):\n"
            "    def test_one_by_one(self):\n"
            f"        self.assertEqual({func}([[7]]), 7)\n"
        ),
    }
    solution = {
        f"{module}.py": (
            f"def {func}(matrix):\n"
            "    return sum(matrix[i][i] for i in range(len(matrix)))\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class TraceHidden(unittest.TestCase):\n"
            f"    def test_values(self):\n"
            f"        self.assertEqual({func}({values}), "
            f"{eval_trace(values)})\n"
            "        self.assertEqual(" + func + "([[1, 2, 0], [3, 4, 5], [6, 7, 8]]), 13)\n"
        ),
    }
    return CodingCase(
        f"code-matrix-{variant}", "matrix",
        f"The public test passes but trace() sums the anti-diagonal. Fix `{func}` in "
        f"`{module}.py` so it returns the main-diagonal sum of a square matrix. Do not edit "
        "the public test.",
        files, solution, hidden, variant,
    )


def eval_trace(text: str) -> int:
    matrix = eval(text, {"__builtins__": {}}, {})
    return sum(matrix[i][i] for i in range(len(matrix)))


def _graph(variant: int) -> CodingCase:
    module = ("reachability", "graph_scan", "walk", "paths")[variant]
    func = ("reachable", "can_reach", "walk_from", "connected")[variant]
    graph = [
        "{'a': ['b'], 'b': ['c'], 'c': [], 'd': ['a']}",
        "{'n1': ['n2', 'n3'], 'n2': ['n4'], 'n3': ['n4'], 'n4': ['n5'], 'n5': []}",
        "{'r': ['x', 'y'], 'x': ['z'], 'y': ['z'], 'z': []}",
        "{'p': ['q'], 'q': ['p'], 'r': []}",
    ][variant]
    expected = [
        "{'a', 'b', 'c'}",
        "{'n1', 'n2', 'n3', 'n4', 'n5'}",
        "{'r', 'x', 'y', 'z'}",
        "{'p', 'q'}",
    ][variant]
    start = ["a", "n1", "r", "p"][variant]
    files = {
        f"{module}.py": (
            f"def {func}(graph, start):\n"
            "    raise NotImplementedError\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class ReachPublic(unittest.TestCase):\n"
            "    def test_self(self):\n"
            f"        self.assertEqual({func}({{'a': []}}, 'a'), {{'a'}})\n"
        ),
    }
    solution = {
        f"{module}.py": (
            f"def {func}(graph, start):\n"
            "    seen = set()\n"
            "    stack = [start]\n"
            "    while stack:\n"
            "        node = stack.pop()\n"
            "        if node in seen:\n"
            "            continue\n"
            "        seen.add(node)\n"
            "        stack.extend(graph.get(node, ()))\n"
            "    return seen\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class ReachHidden(unittest.TestCase):\n"
            "    def test_reach(self):\n"
            f"        self.assertEqual({func}({graph}, '{start}'), {expected})\n"
        ),
    }
    return CodingCase(
        f"code-graph-{variant}", "graph",
        f"Implement `{func}` in `{module}.py`: return the set of nodes reachable from `start` "
        "along the directed edges, including the start node. The public test is the only "
        "visible check.",
        files, solution, hidden, variant,
    )


def _lru(variant: int) -> CodingCase:
    module = ("bounded_cache", "recent_store", "lru_box", "capacity_map")[variant]
    cls = ("BoundedCache", "RecentStore", "LRUBox", "CapacityMap")[variant]
    files = {
        f"{module}.py": (
            f"class {cls}:\n"
            "    def __init__(self, capacity):\n"
            "        raise NotImplementedError\n\n"
            "    def get(self, key):\n"
            "        raise NotImplementedError\n\n"
            "    def put(self, key, value):\n"
            "        raise NotImplementedError\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {cls}\n\n\n"
            "class CachePublic(unittest.TestCase):\n"
            "    def test_round_trip(self):\n"
            f"        cache = {cls}(2)\n"
            "        cache.put('a', 1)\n"
            "        self.assertEqual(cache.get('a'), 1)\n"
            "        self.assertIsNone(cache.get('missing'))\n"
        ),
    }
    solution = {
        f"{module}.py": (
            "from collections import OrderedDict\n\n\n"
            f"class {cls}:\n"
            "    def __init__(self, capacity):\n"
            "        if capacity < 1:\n"
            "            raise ValueError('capacity must be positive')\n"
            "        self.capacity = capacity\n"
            "        self._items = OrderedDict()\n\n"
            "    def get(self, key):\n"
            "        if key not in self._items:\n"
            "            return None\n"
            "        self._items.move_to_end(key)\n"
            "        return self._items[key]\n\n"
            "    def put(self, key, value):\n"
            "        if key in self._items:\n"
            "            self._items.move_to_end(key)\n"
            "        self._items[key] = value\n"
            "        if len(self._items) > self.capacity:\n"
            "            self._items.popitem(last=False)\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {cls}\n\n\n"
            "class CacheHidden(unittest.TestCase):\n"
            "    def test_eviction(self):\n"
            f"        cache = {cls}(2)\n"
            "        cache.put('a', 1)\n"
            "        cache.put('b', 2)\n"
            "        cache.get('a')\n"
            "        cache.put('c', 3)\n"
            "        self.assertIsNone(cache.get('b'))\n"
            "        self.assertEqual(cache.get('a'), 1)\n"
            "        self.assertEqual(cache.get('c'), 3)\n\n"
            "    def test_capacity(self):\n"
            "        with self.assertRaises(ValueError):\n"
            f"            {cls}(0)\n"
        ),
    }
    return CodingCase(
        f"code-lru-{variant}", "cache",
        f"Implement `{cls}` in `{module}.py`: a fixed-capacity least-recently-used cache. "
        "`get` returns None for a miss and marks a hit recent; `put` evicts the least-recently "
        "used key. Capacity below 1 raises ValueError.",
        files, solution, hidden, variant,
    )


def _semver(variant: int) -> CodingCase:
    module = ("versions", "release_tag", "semantic", "version_kit")[variant]
    func = ("compare", "order", "cmp", "rank")[variant]
    left = ["1.2.3-alpha", "2.0.0-rc.1", "0.9.9-beta.2", "3.1.0-alpha.10"][variant]
    right = ["1.2.3", "2.0.0", "0.9.9", "3.1.0-beta.1"][variant]
    expected = -1
    files = {
        f"{module}.py": (
            f"def {func}(left, right):\n"
            "    def parts(text):\n"
            "        return tuple(int(p) for p in text.split('.'))\n"
            "    a, b = parts(left), parts(right)\n"
            "    return (a > b) - (a < b)\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class VersionPublic(unittest.TestCase):\n"
            "    def test_patch(self):\n"
            f"        self.assertEqual({func}('1.2.3', '1.2.4'), -1)\n"
        ),
    }
    solution = {
        f"{module}.py": (
            "def _parse(text):\n"
            "    core, _, pre = text.partition('-')\n"
            "    numbers = tuple(int(p) for p in core.split('.'))\n"
            "    return numbers, pre\n\n\n"
            f"def {func}(left, right):\n"
            "    a, apre = _parse(left)\n"
            "    b, bpre = _parse(right)\n"
            "    if a != b:\n"
            "        return (a > b) - (a < b)\n"
            "    if not apre and not bpre:\n"
            "        return 0\n"
            "    if not apre:\n"
            "        return 1\n"
            "    if not bpre:\n"
            "        return -1\n"
            "    al = [int(p) if p.isdigit() else p for p in apre.split('.')]\n"
            "    bl = [int(p) if p.isdigit() else p for p in bpre.split('.')]\n"
            "    return (al > bl) - (al < bl)\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class VersionHidden(unittest.TestCase):\n"
            "    def test_prerelease_before_release(self):\n"
            f"        self.assertEqual({func}('{left}', '{right}'), {expected})\n\n"
            "    def test_release_equal(self):\n"
            f"        self.assertEqual({func}('4.5.6', '4.5.6'), 0)\n\n"
            "    def test_numeric_prerelease(self):\n"
            f"        self.assertEqual({func}('1.0.0-alpha.2', '1.0.0-alpha.10'), -1)\n"
        ),
    }
    return CodingCase(
        f"code-semver-{variant}", "versions",
        f"Fix `{func}` in `{module}.py`: semantic-version ordering must place a prerelease "
        "before its release, compare numeric prerelease identifiers numerically, and return "
        "-1, 0 or 1.",
        files, solution, hidden, variant,
    )


def _popcount(variant: int) -> CodingCase:
    module = ("bits", "bitwise", "hamming", "popcount_kit")[variant]
    func = ("popcount", "count_bits", "hamming_weight", "ones")[variant]
    value = [0b101101, 0b111100001111, 0xFF00FF, 0b1000000000000001][variant]
    expected = bin(value).count("1")
    files = {
        f"{module}.py": (
            f"def {func}(value):\n"
            "    count = 0\n"
            "    while value:\n"
            "        count += value & 1\n"
            "        value >>= 2\n"
            "    return count\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class BitsPublic(unittest.TestCase):\n"
            "    def test_one(self):\n"
            f"        self.assertEqual({func}(1), 1)\n"
        ),
    }
    solution = {
        f"{module}.py": (
            f"def {func}(value):\n"
            "    count = 0\n"
            "    while value:\n"
            "        value &= value - 1\n"
            "        count += 1\n"
            "    return count\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class BitsHidden(unittest.TestCase):\n"
            "    def test_values(self):\n"
            f"        self.assertEqual({func}({value}), {expected})\n"
            "        self.assertEqual(" + func + "(0), 0)\n"
            "        self.assertEqual(" + func + "(2 ** 63), 1)\n"
        ),
    }
    return CodingCase(
        f"code-bits-{variant}", "bits",
        f"Fix `{func}` in `{module}.py`: the loop shifts by two bits and undercounts. Count "
        "the set bits of a non-negative integer.",
        files, solution, hidden, variant,
    )


def _heap(variant: int) -> CodingCase:
    module = ("minheap", "binary_heap", "priority_store", "heap_kit")[variant]
    cls = ("MinHeap", "BinaryHeap", "PriorityStore", "HeapKit")[variant]
    files = {
        f"{module}.py": (
            f"class {cls}:\n"
            "    def __init__(self):\n"
            "        self.items = []\n\n"
            "    def push(self, value):\n"
            "        self.items.append(value)\n\n"
            "    def pop(self):\n"
            "        if not self.items:\n"
            "            return None\n"
            "        self.items[0], self.items[-1] = self.items[-1], self.items[0]\n"
            "        return self.items.pop()\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {cls}\n\n\n"
            "class HeapPublic(unittest.TestCase):\n"
            "    def test_single(self):\n"
            f"        heap = {cls}()\n"
            "        heap.push(3)\n"
            "        self.assertEqual(heap.pop(), 3)\n"
        ),
    }
    solution = {
        f"{module}.py": (
            f"class {cls}:\n"
            "    def __init__(self):\n"
            "        self.items = []\n\n"
            "    def push(self, value):\n"
            "        self.items.append(value)\n"
            "        i = len(self.items) - 1\n"
            "        while i > 0:\n"
            "            parent = (i - 1) // 2\n"
            "            if self.items[parent] <= self.items[i]:\n"
            "                break\n"
            "            self.items[parent], self.items[i] = self.items[i], self.items[parent]\n"
            "            i = parent\n\n"
            "    def pop(self):\n"
            "        if not self.items:\n"
            "            return None\n"
            "        top = self.items[0]\n"
            "        last = self.items.pop()\n"
            "        if self.items:\n"
            "            self.items[0] = last\n"
            "            i = 0\n"
            "            while True:\n"
            "                left, right = 2 * i + 1, 2 * i + 2\n"
            "                smallest = i\n"
            "                if left < len(self.items) and self.items[left] < self.items[smallest]:\n"
            "                    smallest = left\n"
            "                if right < len(self.items) and self.items[right] < self.items[smallest]:\n"
            "                    smallest = right\n"
            "                if smallest == i:\n"
            "                    break\n"
            "                self.items[i], self.items[smallest] = self.items[smallest], self.items[i]\n"
            "                i = smallest\n"
            "        return top\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {cls}\n\n\n"
            "class HeapHidden(unittest.TestCase):\n"
            "    def test_order(self):\n"
            f"        heap = {cls}()\n"
            "        for value in (5, 1, 4, 2, 3):\n"
            "            heap.push(value)\n"
            "        self.assertEqual([heap.pop() for _ in range(5)], [1, 2, 3, 4, 5])\n"
            "        self.assertIsNone(heap.pop())\n"
        ),
    }
    return CodingCase(
        f"code-heap-{variant}", "heap",
        f"Fix `{cls}` in `{module}.py`: push only appends and pop only swaps the root with the "
        "last item, so neither maintains the min-heap property. Implement both operations; pop "
        "on an empty heap still returns None.",
        files, solution, hidden, variant,
    )


def _path(variant: int) -> CodingCase:
    module = ("pathtools", "path_join", "fs_paths", "uri_path")[variant]
    func = ("join", "combine", "make_path", "assemble")[variant]
    files = {
        f"{module}.py": (
            f"def {func}(base, *parts):\n"
            "    return base + '/' + '/'.join(parts)\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class PathPublic(unittest.TestCase):\n"
            "    def test_simple(self):\n"
            f"        self.assertEqual({func}('/a', 'b'), '/a/b')\n"
        ),
    }
    solution = {
        f"{module}.py": (
            "def " + func + "(base, *parts):\n"
            "    segments = [base.rstrip('/')]\n"
            "    for part in parts:\n"
            "        part = part.strip('/')\n"
            "        if part:\n"
            "            segments.append(part)\n"
            "    return '/'.join(segments) or '/'\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class PathHidden(unittest.TestCase):\n"
            "    def test_slashes(self):\n"
            f"        self.assertEqual({func}('/a/', '/b/', 'c'), '/a/b/c')\n"
            f"        self.assertEqual({func}('/', 'x'), '/x')\n"
            f"        self.assertEqual({func}('/a', '', 'b'), '/a/b')\n"
        ),
    }
    return CodingCase(
        f"code-path-{variant}", "paths",
        f"Fix `{func}` in `{module}.py`: normalize repeated slashes at every join, ignore empty "
        "parts, and never produce a trailing slash unless the result is the root '/'.",
        files, solution, hidden, variant,
    )


def _money(variant: int) -> CodingCase:
    module = ("currency", "money_math", "ledger", "amounts")[variant]
    func = ("round_cents", "to_cents", "round_amount", "cents")[variant]
    values = [("2.675", 2, 268), ("1.005", 2, 100), ("10.555", 2, 1056), ("0.125", 2, 12)][variant]
    files = {
        f"{module}.py": (
            f"def {func}(text, places):\n"
            "    value = float(text)\n"
            "    return round(value, places)\n"
        ),
        "tests/test_public.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class MoneyPublic(unittest.TestCase):\n"
            "    def test_plain(self):\n"
            f"        self.assertEqual({func}('1.234', 2), 1.23)\n"
        ),
    }
    solution = {
        f"{module}.py": (
            "from decimal import Decimal, ROUND_HALF_EVEN\n\n\n"
            f"def {func}(text, places):\n"
            "    quantum = Decimal(1).scaleb(-places)\n"
            "    return float(Decimal(text).quantize(quantum, rounding=ROUND_HALF_EVEN))\n"
        ),
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {func}\n\n\n"
            "class MoneyHidden(unittest.TestCase):\n"
            "    def test_binary_float_trap(self):\n"
            f"        self.assertEqual({func}('{values[0]}', {values[1]}), {values[2] / 100})\n\n"
            "    def test_half_even(self):\n"
            "        self.assertEqual(" + func + "('2.665', 2), 2.66)\n"
        ),
    }
    return CodingCase(
        f"code-money-{variant}", "money",
        f"Fix `{func}` in `{module}.py`: parsing through binary float mis-rounds decimal "
        "amounts. Use Decimal and round half to even at the requested number of places.",
        files, solution, hidden, variant,
    )


BUILDERS = (_matrix, _graph, _lru, _semver, _popcount, _heap, _path, _money)


def cases() -> list[CodingCase]:
    return [builder(variant) for builder, variant in product(BUILDERS, range(4))]


def split(case: CodingCase) -> str:
    return "dev" if case.variant == 3 else "train"
