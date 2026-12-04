#!/usr/bin/env python
"""Build SFT chat rows from translated GSM8K rows: the task's system prompt, the Kinyarwanda question, and the
Kinyarwanda worked solution closed by the answer in ``\\boxed{}``. Rows without a checked solution are skipped.

    python scripts/kinyamath/build_sft.py --input train_kin_nllb.jsonl --output sft_rows.jsonl
"""

import argparse
import json
from pathlib import Path

import yaml

TASK = Path(__file__).with_name("task.yaml")
# "The answer is" in Kinyarwanda, before the boxed number.
ANSWER_LEAD = "Igisubizo ni"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    system_prompt = yaml.safe_load(TASK.read_text(encoding="utf-8"))["system_prompt"]
    items = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in (build_row(item, system_prompt) for item in items) if row is not None]
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} SFT rows from {len(items)} translated items")


if __name__ == "__main__":
    main()
