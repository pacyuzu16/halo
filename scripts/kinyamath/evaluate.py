#!/usr/bin/env python
"""Score a model on Kinyarwanda math: accuracy, how much of each answer is in Kinyarwanda, and answer length.

The model is reached through an OpenAI-compatible server (vLLM serving the base model or a checkpoint). Each item is
sampled once per seed in ``task.yaml``; the summary reports the mean and the per-seed spread.

    python scripts/kinyamath/evaluate.py --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 \
        --data afrimgsm-kin fresh:2026:300 --output results/base

``--data`` takes ``afrimgsm-kin`` (AfriMGSM's human-translated Kinyarwanda test set), ``fresh:<seed>:<n>`` (new items
from fresh_items.py) or a JSONL path with ``question`` and ``answer``.
"""

import argparse
import asyncio
import io
import json
import statistics
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from openai import AsyncOpenAI

from halo.rewards.graders.language import LanguageTerm
from halo.rewards.graders.verifiable import accuracy_reward
from scripts.kinyamath.fresh_items import generate

TASK = Path(__file__).with_name("task.yaml")
AFRIMGSM_KIN = "https://huggingface.co/datasets/masakhane/afrimgsm/resolve/main/data/kin/test.tsv"
# A reply counts as written in Kinyarwanda at this language score or above.
KINYARWANDA_THRESHOLD = 0.7


def load_items(spec: str) -> list[dict]:
    if spec == "afrimgsm-kin":
        with urllib.request.urlopen(AFRIMGSM_KIN) as response:
            frame = pd.read_csv(io.StringIO(response.read().decode("utf-8")), sep="\t", dtype=str)
        # Answers are whole numbers, some stored as "18.0"; the strict accuracy check compares strings.
        return [
            {"id": f"afrimgsm-kin-{i}", "question": q, "answer": a.strip().removesuffix(".0")}
            for i, (q, a) in enumerate(zip(frame["question"], frame["answer_number"], strict=True))
        ]
    if spec.startswith("fresh:"):
        _, seed, n = spec.split(":")
        return generate(int(n), int(seed))
    return [json.loads(line) for line in Path(spec).read_text(encoding="utf-8").splitlines() if line]


async def sample(client: AsyncOpenAI, model: str, system: str, question: str, seed: int, sampling: dict) -> dict:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": question}],
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        max_tokens=sampling["max_tokens"],
        seed=seed,
    )
    return {"text": response.choices[0].message.content or "", "tokens": response.usage.completion_tokens}


async def evaluate(args: argparse.Namespace) -> dict:
    task = yaml.safe_load(TASK.read_text(encoding="utf-8"))
    sampling = task["sampling"]
    (spec,) = (term for term in task["rewards"] if term["source"] == LanguageTerm.source)
    language = LanguageTerm(**{k: v for k, v in spec.items() if k not in ("source", "weight")})
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=4, timeout=600)
    semaphore = asyncio.Semaphore(args.concurrency)
    args.output.mkdir(parents=True, exist_ok=True)
    summary: dict = {"model": args.model, "sampling": sampling, "datasets": {}}

    async def one(item: dict, seed: int) -> dict:
        async with semaphore:
            reply = await sample(client, args.model, task["system_prompt"], item["question"], seed, sampling)
        lang = language.score(reply["text"])
        correct = accuracy_reward([reply["text"]], [item["answer"]])[0]
        return {**item, "seed": seed, **reply, "correct": correct, "language": lang}

    for spec in args.data:
        items = load_items(spec)[: args.limit]
        rows = await asyncio.gather(*(one(item, seed) for seed in sampling["seeds"] for item in items))
        name = spec.replace(":", "-").replace("/", "_")
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        per_seed = [[row for row in rows if row["seed"] == seed] for seed in sampling["seeds"]]
        accuracy = [statistics.fmean(r["correct"] for r in rs) for rs in per_seed]
        summary["datasets"][spec] = {
            "items": len(items),
            "accuracy": statistics.fmean(accuracy),
            "accuracy_per_seed": accuracy,
            "language_score": statistics.fmean(r["language"] for r in rows),
            "share_in_kinyarwanda": statistics.fmean(r["language"] >= KINYARWANDA_THRESHOLD for r in rows),
            "correct_and_in_kinyarwanda": statistics.fmean(
                r["correct"] and r["language"] >= KINYARWANDA_THRESHOLD for r in rows
            ),
            "mean_completion_tokens": statistics.fmean(r["tokens"] for r in rows),
        }
        print(json.dumps({spec: summary["datasets"][spec]}, indent=2), flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server, e.g. vLLM's /v1")
    parser.add_argument("--model", required=True, help="model name the server serves")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--data", nargs="+", default=["afrimgsm-kin", "fresh:2026:300"])
    parser.add_argument("--output", type=Path, required=True, help="folder for per-item replies and summary.json")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items of each dataset")
    parser.add_argument("--concurrency", type=int, default=64)
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == "__main__":
    main()
