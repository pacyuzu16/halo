#!/usr/bin/env python
"""Translate GSM8K training questions to Kinyarwanda through any OpenAI-compatible API (Nebius Token Factory, Mistral,
Baseten, a local vLLM), keeping each question's final answer.

A translation is kept only if every number of the English question appears in it and the ``language`` reward term
scores it as Kinyarwanda; otherwise it is retried, then dropped and counted. Rows already in ``--output`` are skipped,
so an interrupted run resumes where it stopped. Only GSM8K's train split goes in: its test split is what AfriMGSM
translates, and the eval must not see it in training.

    NEBIUS_API_KEY=... python scripts/kinyamath/translate_gsm8k.py --input gsm8k_train.parquet \
        --output train_kin.jsonl --base-url https://api.tokenfactory.nebius.com/v1/ --model <model id> --limit 50
"""

import argparse
import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

from halo.rewards.graders.language import LanguageTerm

SYSTEM_PROMPT = (
    "You translate primary-school math word problems from English into Kinyarwanda, as a fluent Rwandan teacher "
    "would write them for pupils. Rules: write natural, grammatical Kinyarwanda; keep every number exactly as "
    "written, in digits; keep people's names; translate units and money words (dollars become amadolari) and keep "
    "the meaning and the question exactly the same. Reply with the Kinyarwanda translation only, nothing else."
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
# Kinyarwanda writes 1 to 10 as words that agree with the noun ("ibiro bibiri", "amapaji atatu"): each number's stems.
_NUMBER_WORD_RES = {
    str(value): re.compile(rf"\b\w*(?:{stems})\b", re.IGNORECASE)
    for value, stems in {
        1: "rimwe|kimwe|umwe|imwe|limwe",
        2: "biri|byiri",
        3: "tatu|shatu",
        4: "bine|kane|enye|ane",
        5: "tanu|shanu",
        6: "tandatu|sheshatu",
        7: "rindwi",
        8: "munani",
        9: "cyenda",
        10: "cumi",
    }.items()
}


def numbers(text: str) -> Counter:
    """The numbers written in digits; thousands commas and trailing decimal zeros folded ("1,200.50" is "1200.5")."""
    found = _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text))
    return Counter(number.rstrip("0").rstrip(".") if "." in number else number for number in found)


def missing_numbers(english: str, kinyarwanda: str) -> Counter:
    """The English numbers the translation lacks, counting a number from 1 to 10 written as a Kinyarwanda word."""
    missing = numbers(english) - numbers(kinyarwanda)
    for value in list(missing):
        if value in _NUMBER_WORD_RES:
            missing[value] -= len(_NUMBER_WORD_RES[value].findall(kinyarwanda))
    return +missing


def is_faithful(english: str, kinyarwanda: str, term: LanguageTerm, min_language: float) -> bool:
    """Every number of the English question is in the translation, and the translation reads as Kinyarwanda."""
    return not missing_numbers(english, kinyarwanda) and term.score(kinyarwanda) >= min_language


def final_answer(solution: str) -> str:
    return solution.rsplit("####", 1)[-1].strip().replace(",", "")


async def translate(client: AsyncOpenAI, model: str, english: str, temperature: float) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": english}],
        temperature=temperature,
        max_tokens=1024,
    )
    return (response.choices[0].message.content or "").strip()


async def run(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} to the API key of {args.base_url}")
    client = AsyncOpenAI(base_url=args.base_url, api_key=api_key, max_retries=4)
    term = LanguageTerm(min_words=4)
    rows = pd.read_parquet(args.input).reset_index(names="index")
    done = set()
    if args.output.exists():
        done = {json.loads(line)["id"] for line in args.output.read_text(encoding="utf-8").splitlines() if line}
    todo = [row for row in rows.itertuples() if f"gsm8k-train-{row.index}" not in done][: args.limit]
    semaphore = asyncio.Semaphore(args.concurrency)
    stats = Counter()

    async def one(row) -> dict | None:
        async with semaphore:
            for attempt in range(args.attempts):
                try:
                    text = await translate(client, args.model, row.question, 0.2 + 0.3 * attempt)
                except Exception as error:  # noqa: BLE001  an API failure loses this row, not the run
                    stats[f"error:{type(error).__name__}"] += 1
                    return None
                if is_faithful(row.question, text, term, args.min_language):
                    stats["kept"] += 1
                    return {
                        "id": f"gsm8k-train-{row.index}",
                        "question": text,
                        "answer": final_answer(row.answer),
                        "question_en": row.question,
                        "translator": f"{args.base_url} {args.model}",
                    }
                stats["retried"] += 1
            stats["dropped"] += 1
            return None

    with args.output.open("a", encoding="utf-8") as out:
        for done_count, task in enumerate(asyncio.as_completed([one(row) for row in todo]), 1):
            record = await task
            if record is not None:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
            if done_count % 100 == 0 or done_count == len(todo):
                print(f"{done_count}/{len(todo)} {dict(stats)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="GSM8K train parquet (question, answer)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    parser.add_argument("--limit", type=int, default=None, help="translate at most this many new rows")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--min-language", type=float, default=0.7, help="lowest language score kept")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
