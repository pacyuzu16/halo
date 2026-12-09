#!/usr/bin/env python
"""Build SFT chat rows from translated GSM8K rows: the task's system prompt, the Kinyarwanda question, and the
Kinyarwanda worked solution closed by the answer in ``\\boxed{}``. Rows without a checked solution are skipped.

``--english-share`` adds English rows (the English question and solution under the task's English prompt) numbering
that share of the Kinyarwanda rows, so the fine-tune keeps following an English prompt and its ``\\boxed{}`` format.

    python scripts/kinyamath/build_sft.py --input train_kin_nllb.jsonl --output sft_rows.jsonl --english-share 0.5
    python scripts/kinyamath/build_sft.py --input translations.jsonl translations_rephrased.jsonl         --output sft_rows_plus.jsonl --english-share 0.50315
"""

import argparse
import json
import random
from pathlib import Path

import yaml

TASK = Path(__file__).with_name("task.yaml")
# "The answer is" in Kinyarwanda, before the boxed number.
ANSWER_LEAD = "Igisubizo ni"
ENGLISH_ANSWER_LEAD = "The answer is"


def build_row(item: dict, system_prompt: str) -> dict | None:
    if not item.get("solution"):
        return None
    reply = f"{item['solution']}\n\n{ANSWER_LEAD} \\boxed{{{item['answer']}}}."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": item["question"]},
        {"role": "assistant", "content": reply},
    ]
    return {"id": item["id"], "messages": messages}


def build_english_rows(items: list[dict], count: int, system_prompt: str, seed: int) -> list[dict]:
    """``count`` English rows from a fixed random draw of the items with an English solution."""
    pool = [item for item in items if item.get("solution_en")]
    rows = []
    for item in random.Random(seed).sample(pool, min(count, len(pool))):
        reply = f"{item['solution_en']}\n\n{ENGLISH_ANSWER_LEAD} \\boxed{{{item['answer']}}}."
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["question_en"]},
            {"role": "assistant", "content": reply},
        ]
        rows.append({"id": f"{item['id']}-en", "messages": messages})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="translated rows, read in order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--english-share", type=float, default=0.0, help="English rows per Kinyarwanda row")
    parser.add_argument("--seed", type=int, default=0, help="draws the English rows and shuffles the mix")
    args = parser.parse_args()
    task = yaml.safe_load(TASK.read_text(encoding="utf-8"))
    items = [json.loads(line) for path in args.input for line in path.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in (build_row(item, task["system_prompt"]) for item in items) if row is not None]
    if args.english_share:
        count = round(args.english_share * len(rows))
        rows += build_english_rows(items, count, task["english_system_prompt"], args.seed)
        random.Random(args.seed).shuffle(rows)
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} SFT rows from {len(items)} translated items")


if __name__ == "__main__":
    main()
