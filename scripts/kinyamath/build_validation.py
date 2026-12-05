#!/usr/bin/env python
"""Pick the validation questions: GSM8K train questions that never reached training, because their NLLB translation
failed its checks (``translate_nllb.py``'s ``.dropped.txt``). They keep their GSM8K row index, so
``translate_gsm8k.py`` gives them the same ``gsm8k-train-<index>`` ids, and a different translator than training's.

    python scripts/kinyamath/build_validation.py --gsm8k gsm8k_train.parquet --dropped train_kin_nllb.dropped.txt \
        --output heldout400.parquet
    python scripts/kinyamath/translate_gsm8k.py --input heldout400.parquet --output val_heldout.jsonl \
        --base-url https://openrouter.ai/api/v1 --model google/gemini-3.7-flash --api-key-env OPENROUTER_API_KEY
"""

import argparse
import random
from pathlib import Path

import pandas as pd


def pick_heldout(gsm8k: pd.DataFrame, dropped_ids: list[str], size: int, seed: int) -> pd.DataFrame:
    """A fixed random ``size`` of the dropped rows, indexed by their GSM8K row number."""
    indices = [int(row_id.rsplit("-", 1)[1]) for row_id in dropped_ids]
    return gsm8k.loc[sorted(random.Random(seed).sample(indices, min(size, len(indices))))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gsm8k", type=Path, required=True, help="GSM8K train split as parquet")
    parser.add_argument("--dropped", type=Path, required=True, help="translate_nllb.py's .dropped.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    dropped = [line.strip() for line in args.dropped.read_text(encoding="utf-8").splitlines() if line.strip()]
    pick_heldout(pd.read_parquet(args.gsm8k), dropped, args.size, args.seed).to_parquet(args.output)


if __name__ == "__main__":
    main()
