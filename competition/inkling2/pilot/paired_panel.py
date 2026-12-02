"""Summarize complete paired development episodes, counting timeouts as failures."""

import argparse
from collections import Counter
import json
from pathlib import Path

from pilot.families import make_cases
from pilot.prepare import DECODE_SEEDS

ARMS = ("stock", "challenger")
OUTCOMES = frozenset({"success", "failure", "timeout"})


def summarize(families: dict[str, str], seeds: tuple[int, ...], rows: list[dict]) -> dict:
    if not families or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected a nonempty panel with unique decoding seeds")
    expected = {(case, seed, arm) for case in families for seed in seeds for arm in ARMS}
    outcomes = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"case_id", "decode_seed", "arm", "outcome"}:
            raise ValueError("Unexpected episode fields")
        case, seed, arm, outcome = (row[k] for k in ("case_id", "decode_seed", "arm", "outcome"))
        if not all(isinstance(value, str) for value in (case, arm, outcome)) or type(seed) is not int:
            raise ValueError("Invalid episode field types")
        key = (case, seed, arm)
        if key not in expected or key in outcomes:
            raise ValueError("Unexpected or duplicate episode")
        if outcome not in OUTCOMES:
            raise ValueError("Unresolved episode; infrastructure failures are not model outcomes")
        outcomes[key] = outcome
    if set(outcomes) != expected:
        raise ValueError("Incomplete paired panel; refuse partial scores")
    grouped = {name: Counter() for name in sorted(set(families.values()))}
    for case, family in families.items():
        for seed in seeds:
            stock, challenger = (outcomes[(case, seed, arm)] for arm in ARMS)
            counts = grouped[family]
            counts["pairs"] += 1
            for arm, outcome in zip(ARMS, (stock, challenger)):
                counts[f"{arm}_success"] += (outcome == "success")
                counts[f"{arm}_timeout"] += (outcome == "timeout")
            counts["paired_wins"] += (challenger == "success" and stock != "success")
            counts["paired_losses"] += (stock == "success" and challenger != "success")
    per_family = {family: {**counts, "paired_delta": (counts["paired_wins"] - counts["paired_losses"]) / counts["pairs"]}
                  for family, counts in grouped.items()}
    return {"scope": "descriptive development summary; not a confidence interval or promotion decision",
            "pairs": len(outcomes) // len(ARMS), "by_family": per_family,
            "macro_paired_delta": sum(row["paired_delta"] for row in per_family.values()) / len(per_family)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="Read a local JSON list of sanitized, verified development outcomes")
    args = parser.parse_args()
    with args.rows.open("rb") as handle:
        data = handle.read(524_289)
    if len(data) > 524_288:
        parser.error("Development outcome file exceeds size limit")
    rows = json.loads(data)
    if not isinstance(rows, list):
        parser.error("Expected a list of development outcomes")
    print(json.dumps(summarize({case.id: case.family for case in make_cases("dev")}, DECODE_SEEDS, rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
