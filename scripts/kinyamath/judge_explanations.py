#!/usr/bin/env python
"""Compare two models' worked solutions with an LLM judge, blind and in both orders.

Reads two ``evaluate.py`` reply files (``<dataset>.jsonl``), pairs the replies to the same item and seed, and asks a
judge on any OpenAI-compatible API which reply a pupil would learn more from, plus a 1-5 score per reply for sound
steps and for readable Kinyarwanda. Each pair is judged twice with the replies swapped, so a judge that favours a
position cancels out; a pair the two orders disagree on counts as a tie.

    NEBIUS_API_KEY=... python scripts/kinyamath/judge_explanations.py --a results/base/afrimgsm-kin.jsonl \
        --b results/sft/afrimgsm-kin.jsonl --output results/judge --base-url https://api.tokenfactory.nebius.com/v1/ \
        --model <model id> --api-key-env NEBIUS_API_KEY --sample 100
"""

import argparse
import asyncio
import json
import os
import random
import re
import statistics
from pathlib import Path

from openai import AsyncOpenAI

SYSTEM_PROMPT = (
    "You are a strict primary-school math teacher in Rwanda who reads Kinyarwanda. You compare two worked solutions "
    "to the same Kinyarwanda word problem. Judge only what a pupil would read: whether every step is arithmetically "
    "right and follows from the problem, whether the final answer matches the reference, and whether the text is "
    "readable Kinyarwanda (not English, not another language, not repeated or garbled text). Length is not a merit. "
    'Reply with JSON only: {"steps_1": 1-5, "steps_2": 1-5, "kinyarwanda_1": 1-5, "kinyarwanda_2": 1-5, '
    '"better": 1 or 2 or 0 for a tie, "reason": "one short sentence"}'
)
_JSON_RE = re.compile(r"\{.*\}", re.S)
SCORE_KEYS = ("steps", "kinyarwanda")


def load_pairs(path_a: Path, path_b: Path, sample: int, seed: int) -> list[tuple[dict, dict]]:
    """Replies of A and B to the same (id, seed), a fixed random ``sample`` of them."""
    rows_b = {
        (row["id"], row["seed"]): row for row in map(json.loads, path_b.read_text(encoding="utf-8").splitlines())
    }
    pairs = [
        (row, rows_b[key])
        for row in map(json.loads, path_a.read_text(encoding="utf-8").splitlines())
        if (key := (row["id"], row["seed"])) in rows_b
    ]
    pairs.sort(key=lambda pair: (pair[0]["id"], pair[0]["seed"]))
    return random.Random(seed).sample(pairs, min(sample, len(pairs)))


def build_prompt(question: str, answer: str, first: str, second: str) -> str:
    return (
        f"Problem:\n{question.strip()}\n\nReference answer: {answer}\n\n"
        f"Solution 1:\n{first.strip()}\n\nSolution 2:\n{second.strip()}"
    )


def parse_verdict(text: str) -> dict | None:
    """The judge's JSON, or ``None`` when it is missing or out of range."""
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        verdict = json.loads(match.group(0))
        scores = {f"{key}_{i}": int(verdict[f"{key}_{i}"]) for key in SCORE_KEYS for i in (1, 2)}
        better = int(verdict["better"])
    except (ValueError, KeyError, TypeError):
        return None
    if better not in (0, 1, 2) or not all(1 <= score <= 5 for score in scores.values()):
        return None
    return {**scores, "better": better, "reason": str(verdict.get("reason", ""))}


class RequestPacer:
    """Spaces request starts at least ``60 / per_minute`` seconds apart, for providers with a per-minute cap."""

    def __init__(self, per_minute: float) -> None:
        self.interval = 60 / per_minute
        self.lock = asyncio.Lock()
        self.next_start = 0.0

    async def wait(self) -> None:
        async with self.lock:
            loop = asyncio.get_running_loop()
            delay = self.next_start - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            self.next_start = loop.time() + self.interval


async def judge(client: AsyncOpenAI, model: str, prompt: str, attempts: int, pacer: RequestPacer) -> dict | None:
    for _ in range(attempts):
        await pacer.wait()
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1500,
        )
        if (verdict := parse_verdict(response.choices[0].message.content or "")) is not None:
            return verdict
    return None


def combine(a_first: dict, b_first: dict) -> dict:
    """One pair's result from both orders: scores averaged, the winner kept only when both orders agree."""
    winner_a_first = {1: "a", 2: "b", 0: "tie"}[a_first["better"]]
    winner_b_first = {1: "b", 2: "a", 0: "tie"}[b_first["better"]]
    return {
        **{
            f"{key}_{side}": (a_first[f"{key}_{i}"] + b_first[f"{key}_{j}"]) / 2
            for key in SCORE_KEYS
            for side, i, j in (("a", 1, 2), ("b", 2, 1))
        },
        "winner": winner_a_first if winner_a_first == winner_b_first else "tie",
        "reasons": [a_first["reason"], b_first["reason"]],
    }


def summarize(results: list[dict]) -> dict:
    winners = [result["winner"] for result in results]
    return {
        "pairs": len(results),
        **{
            f"{key}_{side}": statistics.fmean(r[f"{key}_{side}"] for r in results)
            for key in SCORE_KEYS
            for side in "ab"
        },
        **{f"{side}_wins": winners.count(side) / len(results) for side in ("a", "b", "tie")},
    }


async def run(args: argparse.Namespace) -> dict:
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ[args.api_key_env], max_retries=4, timeout=300)
    semaphore = asyncio.Semaphore(args.concurrency)
    pacer = RequestPacer(args.requests_per_minute)

    async def one(a: dict, b: dict) -> dict | None:
        async with semaphore:
            a_first, b_first = await asyncio.gather(
                judge(
                    client,
                    args.model,
                    build_prompt(a["question"], a["answer"], a["text"], b["text"]),
                    args.attempts,
                    pacer,
                ),
                judge(
                    client,
                    args.model,
                    build_prompt(a["question"], a["answer"], b["text"], a["text"]),
                    args.attempts,
                    pacer,
                ),
            )
        if a_first is None or b_first is None:
            return None
        return {"id": a["id"], "seed": a["seed"], **combine(a_first, b_first)}

    pairs = load_pairs(args.a, args.b, args.sample, args.seed)
    judged = await asyncio.gather(*(one(a, b) for a, b in pairs))
    results = [result for result in judged if result is not None]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "judgments.jsonl").open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(result, ensure_ascii=False) + "\n" for result in results)
    summary = {"judge": args.model, "a": str(args.a), "b": str(args.b), "unparsed": len(pairs) - len(results)}
    summary |= summarize(results)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="evaluate.py replies of model A")
    parser.add_argument("--b", type=Path, required=True, help="evaluate.py replies of model B, same dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument(
        "--requests-per-minute", type=float, default=18, help="stay under the provider's per-minute cap"
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
