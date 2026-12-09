#!/usr/bin/env python
"""Translate GSM8K training questions to Kinyarwanda with NLLB-200 on Modal, keeping each question's final answer.

The question and the prose lines of GSM8K's worked solution are translated sentence by sentence
(``Translator.translate_nllb`` in modal_jobs.py); arithmetic lines stay as written. The same check as translate_gsm8k.py decides what is kept: every number of the English
question survives and the language term scores the result as Kinyarwanda. A row whose solution fails the check keeps ``solution: null``. Rows in ``--output``, and those listed as dropped beside it, are skipped.
A row is named by the input's ``id`` column if it has one (build_rephrased.py writes it), else ``gsm8k-train-<row>``.

    python scripts/kinyamath/translate_nllb.py --input gsm8k_train.parquet --output train_kin_nllb.jsonl --limit 200
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import modal
import pandas as pd

from halo.rewards.graders.language import LanguageTerm
from scripts.kinyamath.translate_gsm8k import final_answer, is_faithful

# A sentence ends at . ? ! followed by space; "3.5" and "Mr. " stay whole enough for NLLB.
_SENTENCE_RE = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9\"'$])")
_CALCULATOR_RE = re.compile(r"<<[^>]*>>")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]


def solution_lines(solution: str) -> list[str]:
    """GSM8K's worked solution without its calculator marks and its final ``#### answer`` line."""
    body = _CALCULATOR_RE.sub("", solution.rsplit("####", 1)[0])
    return [line.strip() for line in body.splitlines() if line.strip()]


def is_arithmetic(line: str) -> bool:
    """A line with fewer than three words is arithmetic, kept as written rather than translated."""
    return len(_WORD_RE.findall(line)) < 3


def build_plan(question: str, solution: str) -> tuple[list[str], list[list[str | None]]]:
    """The question's sentences, and per solution line its sentences to translate (``[None]`` keeps the line)."""
    return sentences(question), [
        [None] if is_arithmetic(line) else sentences(line) for line in solution_lines(solution)
    ]


def run(args: argparse.Namespace) -> None:
    term = LanguageTerm(min_words=4)
    rows = pd.read_parquet(args.input).reset_index(names="index")
    if "id" not in rows:
        rows["id"] = [f"gsm8k-train-{i}" for i in rows["index"]]
    dropped_path = args.output.with_suffix(".dropped.txt")
    done = set(dropped_path.read_text(encoding="utf-8").split()) if dropped_path.exists() else set()
    if args.output.exists():
        done |= {json.loads(line)["id"] for line in args.output.read_text(encoding="utf-8").splitlines() if line}
    todo = [row for row in rows.itertuples() if row.id not in done][: args.limit]
    plans = [build_plan(row.question, row.answer) for row in todo]
    flat = [s for question, lines in plans for s in [*question, *(x for line in lines for x in line if x is not None)]]
    print(f"{len(todo)} questions, {len(flat)} sentences", flush=True)
    translator = modal.Cls.from_name("kinyamath", "Translator")()
    calls = [flat[start : start + args.chunk] for start in range(0, len(flat), args.chunk)]
    translated = iter([line for batch in translator.translate_nllb.map(calls) for line in batch])
    stats = Counter()
    with args.output.open("a", encoding="utf-8") as out, dropped_path.open("a", encoding="utf-8") as dropped:
        for row, (question, lines) in zip(todo, plans, strict=True):
            text = " ".join(next(translated) for _ in question)
            english_lines = solution_lines(row.answer)
            kin_lines = [
                english if parts == [None] else " ".join(next(translated) for _ in parts)
                for english, parts in zip(english_lines, lines, strict=True)
            ]
            if not is_faithful(row.question, text, term, args.min_language):
                stats["dropped"] += 1
                dropped.write(f"{row.id}\n")
                continue
            solution = "\n".join(kin_lines)
            solution_ok = is_faithful("\n".join(english_lines), solution, term, args.min_language)
            stats["kept"] += 1
            stats["with_solution"] += solution_ok
            record = {
                "id": row.id,
                "question": text,
                "answer": final_answer(row.answer),
                "solution": solution if solution_ok else None,
                "question_en": row.question,
                "solution_en": "\n".join(english_lines),
                "translator": "facebook/nllb-200-3.3B",
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(dict(stats), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--input", type=Path, required=True, help="parquet of question and answer in GSM8K layout, optional id"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="translate at most this many new rows")
    parser.add_argument("--chunk", type=int, default=2000, help="sentences per Modal call; calls run in parallel")
    parser.add_argument("--min-language", type=float, default=0.7, help="lowest language score kept")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
