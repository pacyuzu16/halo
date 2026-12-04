#!/usr/bin/env python
"""Keep the scored offline-GRPO rows whose completions' rewards differ: a group where every completion earns the same
reward has zero advantage everywhere and carries no policy gradient, so training on it only spends GPU time.

    python scripts/kinyamath/keep_informative.py --input round1_scored.jsonl --output round1_train.jsonl
"""

import argparse
import json
from pathlib import Path


def is_informative(row: dict, min_spread: float) -> bool:
    return max(row["rewards"]) - min(row["rewards"]) >= min_spread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-spread", type=float, default=0.05, help="smallest max-min reward gap kept")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    kept = [row for row in rows if is_informative(row, args.min_spread)]
    with args.output.open("w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    rewards = [reward for row in rows for reward in row["rewards"]]
    print(f"kept {len(kept)} of {len(rows)} groups; mean reward {sum(rewards) / max(len(rewards), 1):.3f}")


if __name__ == "__main__":
    main()
