#!/usr/bin/env python
"""Sample several completions per Kinyarwanda question from a served policy and write Halo's offline-GRPO rows.

Each row holds ``prompt`` (the task's system prompt and the question), ``completions`` (one assistant message per
sample) and ``answer``; ``scripts/before_training/score_offline_grpo.py scripts/kinyamath/task.yaml
--answer_field answer`` then adds ``rewards``. Questions already in ``--output`` are skipped, so a run resumes.

    python scripts/kinyamath/rollouts.py --base-url https://<serve-url>/v1 --model policy \
        --input train_kin.jsonl --output round1.jsonl --n 8 --limit 2000
"""

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import yaml
from openai import AsyncOpenAI

TASK = Path(__file__).with_name("task.yaml")


async def run(args: argparse.Namespace) -> None:
    task = yaml.safe_load(TASK.read_text(encoding="utf-8"))
    items = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    random.Random(args.seed).shuffle(items)
    done = set()
    if args.output.exists():
        done = {json.loads(line)["id"] for line in args.output.read_text(encoding="utf-8").splitlines() if line}
    todo = [item for item in items if item["id"] not in done][: args.limit]
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "EMPTY"), timeout=900)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(item: dict) -> dict | None:
        prompt = [{"role": "system", "content": task["system_prompt"]}, {"role": "user", "content": item["question"]}]
        async with semaphore:
            try:
                response = await client.chat.completions.create(
                    model=args.model,
                    messages=prompt,
                    n=args.n,
                    temperature=args.temperature,
                    top_p=1.0,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                )
            except Exception as error:  # noqa: BLE001  a failed request loses this question, not the run
                print(f"{item['id']}: {type(error).__name__}: {error}", flush=True)
                return None
        completions = [[{"role": "assistant", "content": c.message.content or ""}] for c in response.choices]
        return {"id": item["id"], "prompt": prompt, "completions": completions, "answer": item["answer"]}

    with args.output.open("a", encoding="utf-8") as out:
        for count, task_future in enumerate(asyncio.as_completed([one(item) for item in todo]), 1):
            row = await task_future
            if row is not None:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            if count % 100 == 0 or count == len(todo):
                print(f"{count}/{len(todo)} questions sampled", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="KINYAMATH_VLLM_KEY")
    parser.add_argument("--input", type=Path, required=True, help="JSONL with id, question, answer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=8, help="completions per question (the GRPO group)")
    parser.add_argument("--limit", type=int, default=None, help="sample at most this many new questions")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=32)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
