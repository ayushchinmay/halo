"""Harder v2 coding cases: multi-file repos, algorithmic specs, CLI recovery.

Every case carries a buggy tree, a complete solution tree and hidden tests. `v2_render`
executes the hidden tests before and after the repair and refuses a case that does not
flip from fail to pass. Prompts and identifiers are disjoint from `coding_eval.tasks`.
"""

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class RepoCase:
    id: str
    domain: str
    prompt: str
    files: dict[str, str]
    solution: dict[str, str]
    visible: dict[str, str]
    hidden: dict[str, str]
    variant: int
    kind: str


DOMAINS = (
    ("billing", "Invoice", "amount", "rate", "threshold"),
    ("inventory", "Sku", "quantity", "markup", "floor"),
    ("shipping", "Parcel", "weight", "surcharge", "cutoff"),
    ("auth", "Session", "ttl", "refresh", "window"),
    ("catalog", "Variant", "price", "discount", "minimum"),
    ("ledger", "Entry", "cents", "fx", "balance"),
    ("routing", "Leg", "miles", "factor", "limit"),
    ("metering", "Sample", "units", "scale", "quota"),
    ("queue", "Job", "cost", "multiplier", "cap"),
    ("search", "Hit", "score", "boost", "floor"),
    ("payroll", "Line", "hours", "rate", "overtime"),
    ("booking", "Stay", "nights", "tax", "minimum"),
    ("alerts", "Signal", "count", "weight", "cutoff"),
    ("backups", "Archive", "bytes", "ratio", "ceiling"),
    ("tickets", "Ticket", "minutes", "rate", "limit"),
    ("metrics", "Gauge", "value", "scale", "floor"),
)

PATTERNS = ("threshold", "offbyone", "dedupe", "sort", "rounding", "fallback")


def _rows(domain_idx: int, variant: int) -> list[tuple[str, int]]:
    base = 3 + domain_idx
    rows = [
        (f"k{variant}a", base + variant),
        (f"k{variant}b", 0),
        (f"k{variant}c", 7 + variant % 5),
        (f"k{variant}a", base + variant + 1),
        (f"k{variant}d", 2 + variant % 3),
    ]
    if variant % 3 == 0:
        rows.append((f"k{variant}e", -1 - variant % 4))
    return rows


def _reference(pattern: str, rows, rate: float, threshold: int) -> int:
    values = [(key, value) for key, value in rows if value is not None]
    if pattern == "dedupe":
        unique = {}
        for key, value in values:
            if key not in unique:
                unique[key] = value
        values = list(unique.items())
    if pattern == "sort":
        values = sorted(values, key=lambda pair: pair[1])
    total = 0
    for _, value in values:
        if pattern == "threshold":
            if value >= threshold:
                total += value
        elif pattern in ("offbyone", "sort", "dedupe"):
            total += value
        elif pattern == "rounding":
            total += value
        elif pattern == "fallback":
            total += value
    if pattern == "rounding":
        return round(total * rate, 2)
    if pattern == "fallback":
        return round(total * rate)
    return round(total * rate)


def _models(domain: str, item: str, field: str, pattern: str) -> tuple[str, str]:
    buggy = (
        "from dataclasses import dataclass\n\n\n"
        f"@dataclass(frozen=True)\nclass {item}:\n"
        f"    key: str\n    {field}: int\n\n\n"
        f"def normalize(rows):\n"
        f"    return [{item}(str(k), int(v)) for k, v in rows if v]\n"
    )
    fixed = buggy.replace("if v]", "if v is not None]")
    return buggy, fixed


def _logic(domain: str, item: str, field: str, pattern: str) -> tuple[str, str]:
    buggy_body = {
        "threshold": f"        if item.{field} > threshold:\n            total += item.{field}\n",
        "offbyone": f"    for item in items[:-1]:\n        total += item.{field}\n",
        "dedupe": f"    for item in items:\n        total += item.{field}\n",
        "sort": f"    for item in sorted(items, key=lambda row: row.key, reverse=True):\n        total += item.{field}\n",
        "rounding": f"    for item in items:\n        total += item.{field}\n",
        "fallback": f"    for item in items:\n        total += item.{field} or 0\n",
    }[pattern]
    buggy = (
        f"from {domain}_models import {item}\n\n\n"
        f"def compute(items, rate: float, threshold: int) -> int:\n"
        "    total = 0\n"
        + buggy_body
        + ("    return int(total * rate)\n" if pattern == "rounding" else "    return round(total * rate)\n")
    )
    fixed_body = {
        "threshold": f"    for item in items:\n        if item.{field} >= threshold:\n            total += item.{field}\n",
        "offbyone": f"    for item in items:\n        total += item.{field}\n",
        "dedupe": f"    seen = set()\n    for item in items:\n        if item.key in seen:\n            continue\n        seen.add(item.key)\n        total += item.{field}\n",
        "sort": f"    for item in sorted(items, key=lambda row: row.{field}):\n        total += item.{field}\n",
        "rounding": f"    for item in items:\n        total += item.{field}\n",
        "fallback": f"    for item in items:\n        total += item.{field}\n",
    }[pattern]
    fixed = (
        f"from {domain}_models import {item}\n\n\n"
        f"def compute(items, rate: float, threshold: int) -> int:\n"
        "    total = 0\n"
        + fixed_body
        + ("    return round(total * rate, 2)\n" if pattern == "rounding" else "    return round(total * rate)\n")
    )
    return buggy, fixed


def _cli(domain: str, item: str, field: str) -> str:
    return (
        "import argparse\nimport json\n\n"
        f"from {domain}_models import normalize\n"
        f"from {domain}_logic import compute\n\n\n"
        "def main(argv=None):\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--rows', required=True)\n"
        "    parser.add_argument('--rate', type=float, default=1.0)\n"
        "    parser.add_argument('--threshold', type=int, default=0)\n"
        "    args = parser.parse_args(argv)\n"
        "    rows = json.loads(args.rows)\n"
        f"    print(json.dumps({{'total': compute(normalize(rows), args.rate, args.threshold)}}))\n\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def multi_case(domain_idx: int, variant: int) -> RepoCase:
    domain, item, field, rate_name, threshold_name = DOMAINS[domain_idx]
    pattern = PATTERNS[domain_idx % len(PATTERNS)]
    rows = _rows(domain_idx, variant)
    rate = round(1.05 + (variant % 4) * 0.1, 2)
    threshold = 4 + variant % 7
    expected = _reference(pattern, rows, rate, threshold)
    models_buggy, models_fixed = _models(domain, item, field, pattern)
    logic_buggy, logic_fixed = _logic(domain, item, field, pattern)
    cli = _cli(domain, item, field)
    public_rows = [[f"p{variant}", 2 + variant % 3], [f"q{variant}", 0]]
    public_expected = _reference(pattern, public_rows, 1.0, 1)
    files = {
        f"{domain}_models.py": models_buggy,
        f"{domain}_logic.py": logic_buggy,
        f"{domain}_cli.py": cli,
        "tests/test_public.py": (
            "import json\nimport unittest\n\n"
            f"from {domain}_cli import main\n"
            f"from {domain}_logic import compute\n"
            f"from {domain}_models import normalize\n\n\n"
            "class Public(unittest.TestCase):\n"
            "    def test_zero_survives(self):\n"
            f"        rows = {public_rows!r}\n"
            f"        self.assertEqual(len(normalize(rows)), 2)\n"
            f"        self.assertEqual(compute(normalize(rows), 1.0, 1), {public_expected})\n"
        ),
    }
    solution = {
        f"{domain}_models.py": models_fixed,
        f"{domain}_logic.py": logic_fixed,
    }
    hidden = {
        "hidden_tests/test_hidden.py": (
            "import io\nimport json\nimport unittest\nfrom contextlib import redirect_stdout\n\n"
            f"from {domain}_cli import main\n"
            f"from {domain}_logic import compute\n"
            f"from {domain}_models import normalize\n\n\n"
            "class Hidden(unittest.TestCase):\n"
            "    def test_repair(self):\n"
            f"        rows = {rows!r}\n"
            f"        self.assertEqual(len(normalize(rows)), {len(rows)})\n"
            f"        self.assertEqual(compute(normalize(rows), {rate}, {threshold}), {expected})\n"
            "        out = io.StringIO()\n"
            f"        with redirect_stdout(out):\n"
            f"            main(['--rows', json.dumps(rows), '--rate', '{rate}', '--threshold', '{threshold}'])\n"
            f"        self.assertEqual(json.loads(out.getvalue())['total'], {expected})\n"
        ),
    }
    prompt = (
        f"The `{domain}` CLI returns the wrong total for rows with zero or boundary values "
        f"(variant {variant}). Repair `{domain}_models.normalize` and `{domain}_logic.compute`; "
        f"leave `{domain}_cli.py` and the public test unchanged. Run the public tests when done."
    )
    return RepoCase(f"v2-multi-{domain}-{variant}", domain, prompt, files, solution,
                    files["tests/test_public.py"], hidden, variant, "multi")


# --- algorithmic specs -------------------------------------------------------

ALG_SPECS = ("merge_intervals", "first_missing", "top_k", "left_bound",
             "union_count", "trie_prefix", "ring_buffer", "run_length")


def _alg_values(spec: str, variant: int):
    if spec == "merge_intervals":
        base = variant % 5
        return [[1 + base, 3 + base], [2 + base, 4 + base], [8 + base, 9 + base], [9 + base, 12 + base]]
    if spec == "first_missing":
        return [1, 2, 0, 3 + variant % 4, -1, 4 + variant % 4]
    if spec == "top_k":
        return [("a", 3 + variant % 3), ("b", 5), ("c", 5 + variant % 2), ("d", 1), ("e", 4)]
    if spec == "left_bound":
        return [[1, 3, 3, 3, 7, 9], 3]
    if spec == "union_count":
        return 6 + variant % 4
    if spec == "trie_prefix":
        return [["apple", "app", "april", "banana"], "ap"]
    if spec == "ring_buffer":
        return [1 + variant % 3, [1, 2, 3, 4, 5]]
    return ["aaabbc", "a3b2c1"]


def _alg_expected(spec: str, value):
    if spec == "merge_intervals":
        out = []
        for start, end in sorted(value):
            if out and start <= out[-1][1]:
                out[-1][1] = max(out[-1][1], end)
            else:
                out.append([start, end])
        return out
    if spec == "first_missing":
        seen = set(value)
        candidate = 1
        while candidate in seen:
            candidate += 1
        return candidate
    if spec == "top_k":
        counts = {}
        for key, count in value:
            counts[key] = count
        return [key for key, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:2]]
    if spec == "left_bound":
        array, target = value
        low, high = 0, len(array)
        while low < high:
            mid = (low + high) // 2
            if array[mid] < target:
                low = mid + 1
            else:
                high = mid
        return low
    if spec == "union_count":
        n = value
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, b in ((0, 1), (1, 2), (3, 4)):
            if max(a, b) < n:
                ra, rb = find(a), find(b)
                parent[ra] = rb
        return len({find(i) for i in range(n)})
    if spec == "trie_prefix":
        words, prefix = value
        return sorted(word for word in words if word.startswith(prefix))
    if spec == "ring_buffer":
        capacity, values = value
        return values[-capacity:]
    source, _ = value
    out = []
    index = 0
    while index < len(source):
        run = 1
        while index + run < len(source) and source[index + run] == source[index]:
            run += 1
        out.append(f"{source[index]}{run}")
        index += run
    return "".join(out)


def alg_case(spec_idx: int, variant: int) -> RepoCase:
    spec = ALG_SPECS[spec_idx]
    value = _alg_values(spec, variant)
    expected = _alg_expected(spec, value)
    if spec in ("left_bound", "trie_prefix", "ring_buffer"):
        call_args = f"{value[0]!r}, {value[1]!r}"
    elif spec == "run_length":
        call_args = repr(value[0])
    else:
        call_args = repr(value)
    module = f"v2_{spec}"
    signature = {
        "merge_intervals": "def merge(intervals):",
        "first_missing": "def first_missing(values):",
        "top_k": "def top_two(pairs):",
        "left_bound": "def lower_bound(array, target):",
        "union_count": "def component_count(n):",
        "trie_prefix": "def with_prefix(words, prefix):",
        "ring_buffer": "def recent(capacity, values):",
        "run_length": "def encode(text):",
    }[spec]
    buggy_body = {
        "merge_intervals": "    return intervals\n",
        "first_missing": "    return 1\n",
        "top_k": "    return [key for key, _ in pairs]\n",
        "left_bound": "    return 0\n",
        "union_count": "    return n\n",
        "trie_prefix": "    return words\n",
        "ring_buffer": "    return values\n",
        "run_length": "    return text\n",
    }[spec]
    solution_body = {
        "merge_intervals": (
            "    ordered = sorted(intervals)\n"
            "    out = []\n"
            "    for start, end in ordered:\n"
            "        if out and start <= out[-1][1]:\n"
            "            out[-1][1] = max(out[-1][1], end)\n"
            "        else:\n"
            "            out.append([start, end])\n"
            "    return out\n"
        ),
        "first_missing": (
            "    seen = set(values)\n"
            "    candidate = 1\n"
            "    while candidate in seen:\n"
            "        candidate += 1\n"
            "    return candidate\n"
        ),
        "top_k": (
            "    counts = {}\n"
            "    for key, count in pairs:\n"
            "        counts[key] = count\n"
            "    return [key for key, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:2]]\n"
        ),
        "left_bound": (
            "    low, high = 0, len(array)\n"
            "    while low < high:\n"
            "        mid = (low + high) // 2\n"
            "        if array[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid\n"
            "    return low\n"
        ),
        "union_count": (
            "    parent = list(range(n))\n"
            "    def find(x):\n"
            "        while parent[x] != x:\n"
            "            parent[x] = parent[parent[x]]\n"
            "            x = parent[x]\n"
            "        return x\n"
            "    for a, b in ((0, 1), (1, 2), (3, 4)):\n"
            "        if max(a, b) < n:\n"
            "            parent[find(a)] = find(b)\n"
            "    return len({find(i) for i in range(n)})\n"
        ),
        "trie_prefix": "    return sorted(word for word in words if word.startswith(prefix))\n",
        "ring_buffer": "    return values[-capacity:]\n",
        "run_length": (
            "    out = []\n"
            "    index = 0\n"
            "    while index < len(text):\n"
            "        run = 1\n"
            "        while index + run < len(text) and text[index + run] == text[index]:\n"
            "            run += 1\n"
            "        out.append(f'{text[index]}{run}')\n"
            "        index += run\n"
            "    return ''.join(out)\n"
        ),
    }[spec]
    return RepoCase(
        f"v2-alg-{spec}-{variant}", spec,
        f"Implement `{signature.split('(')[0].replace('def ', '')}` in `{module}.py`: "
        f"{_alg_prompt(spec)} Variant {variant}. The public test is minimal; hidden tests cover edge cases.",
        {f"{module}.py": signature + "\n" + buggy_body,
         "tests/test_public.py": (
             "import unittest\n\n"
             f"from {module} import {signature.split('(')[0].replace('def ', '')}\n\n\n"
             "class Public(unittest.TestCase):\n"
             "    def test_smoke(self):\n"
             f"        self.assertIsNotNone({signature.split('(')[0].replace('def ', '')}({_alg_smoke(spec)}))\n"
         )},
        {f"{module}.py": signature + "\n" + solution_body},
        {},
        {"hidden_tests/test_hidden.py": (
            "import unittest\n\n"
            f"from {module} import {signature.split('(')[0].replace('def ', '')}\n\n\n"
            "class Hidden(unittest.TestCase):\n"
            "    def test_value(self):\n"
            f"        self.assertEqual({signature.split('(')[0].replace('def ', '')}({call_args}), {expected!r})\n"
        )},
        variant, "algorithmic",
    )


def _alg_prompt(spec: str) -> str:
    return {
        "merge_intervals": "merge overlapping or touching closed intervals and return sorted [start, end] pairs.",
        "first_missing": "return the smallest positive integer absent from the list.",
        "top_k": "return the two keys with the highest counts, ties broken by key.",
        "left_bound": "return the first index whose value is >= target (len(array) if none).",
        "union_count": "count connected components after unioning (0,1), (1,2) and (3,4).",
        "trie_prefix": "return the sorted words that start with prefix.",
        "ring_buffer": "return the last `capacity` values in order.",
        "run_length": "encode runs as character plus count, for example aaabbc -> a3b2c1.",
    }[spec]


def _alg_smoke(spec: str) -> str:
    return {
        "merge_intervals": "[[1, 2], [2, 3]]",
        "first_missing": "[1, 2, 0]",
        "top_k": "[('a', 2), ('b', 1)]",
        "left_bound": "[1, 3], 3",
        "union_count": "4",
        "trie_prefix": "['app', 'apple'], 'ap'",
        "ring_buffer": "2, [1, 2, 3]",
        "run_length": "'aab'",
    }[spec]


# --- CLI recovery ------------------------------------------------------------

CLI_CASES = (
    ("missing_env", "REGISTRY_URL", "os.environ['REGISTRY_URL']"),
    ("bad_flag", "--dryrun", "parser.add_argument('--dryrun')"),
    ("bad_json", "config.json", "json.loads(open('config.json').read())"),
    ("stale_lock", "run.lock", "open('run.lock', 'x').close()"),
    ("wrong_cwd", "data/input.csv", "open('data/input.csv').read()"),
    ("missing_import", "definitely_missing_v2", "import definitely_missing_v2"),
)


def cli_case(spec_idx: int, variant: int) -> RepoCase:
    name = CLI_CASES[spec_idx][0]
    expected = f"ok-{name}-{variant}"
    run_sh = "python main.py\n"
    files: dict[str, str] = {}
    solution: dict[str, str] = {}

    def base(body: str, imports: str = "") -> str:
        return imports + "\ndef main():\n" + body + f"\n    print('{expected}')\n\nif __name__ == '__main__':\n    main()\n"

    if name == "missing_env":
        files["main.py"] = base("    value = os.environ['REGISTRY_URL']\n    assert value", "import os\n")
        solution["main.py"] = base("    value = os.environ.get('REGISTRY_URL', 'local')\n    assert value", "import os\n")
    elif name == "bad_flag":
        files["main.py"] = (
            "import argparse\n\ndef main(argv=None):\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('--dryrun', action='store_true')\n"
            "    args = parser.parse_args(argv)\n"
            f"    print('{expected}')\n\nif __name__ == '__main__':\n    main()\n"
        )
        solution["main.py"] = files["main.py"].replace("--dryrun", "--dry-run")
        run_sh = "python main.py --dry-run\n"
    elif name == "bad_json":
        files["main.py"] = base("    data = json.loads(open('config.json').read())\n    assert data", "import json\n")
        solution["main.py"] = files["main.py"]
        files["config.json"] = "{name: " + expected + ", attempt: " + str(variant) + "}\n"
        solution["config.json"] = json.dumps({"name": expected, "attempt": variant}) + "\n"
    elif name == "stale_lock":
        files["main.py"] = base("    open('run.lock', 'x').close()", "import os\n")
        solution["main.py"] = base(
            "    try:\n        os.remove('run.lock')\n    except FileNotFoundError:\n        pass", "import os\n")
        files["run.lock"] = "locked\n"
    elif name == "wrong_cwd":
        files["main.py"] = base("    data = open('data/input.csv').read()\n    assert data")
        solution["main.py"] = base(
            "    data = (Path(__file__).parent / 'data' / 'input.csv').read_text()\n    assert data",
            "from pathlib import Path\n")
        files["data/input.csv"] = "a,b\n1,2\n"
        run_sh = "cd /tmp && python \"$OLDPWD/main.py\"\n"
    else:  # missing_import
        files["main.py"] = base("    assert True", "import definitely_missing_v2\n")
        solution["main.py"] = base("    assert True")

    files["run.sh"] = run_sh
    return RepoCase(
        f"v2-cli-{name}-{variant}", name,
        f"The command `bash run.sh` fails. Diagnose the stderr, repair the project without "
        f"weakening the check, and make it print `{expected}`. Leave `run.sh` unchanged.",
        files, solution, {}, {"hidden_tests/test_hidden.py": (
            "import subprocess\nimport unittest\nfrom pathlib import Path\n\n\n"
            "class Hidden(unittest.TestCase):\n"
            "    def test_command(self):\n"
            "        root = Path(__file__).resolve().parent.parent\n"
            "        out = subprocess.run(['bash', 'run.sh'], cwd=root, capture_output=True, text=True, timeout=30)\n"
            f"        self.assertEqual(out.returncode, 0)\n"
            f"        self.assertIn('{expected}', out.stdout)\n"
        )}, variant, "cli",
    )


def cases() -> list[RepoCase]:
    out = []
    for domain_idx in range(len(DOMAINS)):
        for variant in range(20):
            out.append(multi_case(domain_idx, variant))
    for spec_idx in range(len(ALG_SPECS)):
        for variant in range(12):
            out.append(alg_case(spec_idx, variant))
    for spec_idx in range(len(CLI_CASES)):
        for variant in range(10):
            out.append(cli_case(spec_idx, variant))
    return out
