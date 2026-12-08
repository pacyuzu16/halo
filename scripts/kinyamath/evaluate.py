#!/usr/bin/env python
"""Score a model on Kinyarwanda math: accuracy, how much of each answer is in Kinyarwanda, and answer length.

Without ``--base-url`` the model (a Hub ID or a local checkpoint) is loaded with transformers on the local GPU; with
it, the model is reached through an OpenAI-compatible server such as vLLM. Each item is sampled once per seed in
``task.yaml``; the summary reports the mean and the per-seed spread.

    python scripts/kinyamath/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --output results/base
    python scripts/kinyamath/evaluate.py --base-url http://localhost:8000/v1 --model policy --output results/served

``--data`` takes ``afrimgsm-kin`` (AfriMGSM's human-translated Kinyarwanda test set), ``gsm8k-en`` (GSM8K's English
test split, a check that English math did not regress), ``fresh:<seed>:<n>`` (new items from fresh_items.py) or a
JSONL path with ``question`` and ``answer``.
"""

import argparse
import asyncio
import json
import statistics
from pathlib import Path

import pandas as pd
import torch
import yaml
from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.rewards.graders.language import LanguageTerm
from halo.rewards.graders.verifiable import accuracy_reward
from scripts.kinyamath.fresh_items import generate
from scripts.kinyamath.translate_gsm8k import final_answer

TASK = Path(__file__).with_name("task.yaml")
AFRIMGSM = "masakhane/afrimgsm"
GSM8K = "openai/gsm8k"
# A reply counts as written in Kinyarwanda at this language score or above.
KINYARWANDA_THRESHOLD = 0.7


def load_items(spec: str) -> list[dict]:
    if spec == "afrimgsm-kin":
        path = hf_hub_download(AFRIMGSM, "data/kin/test.tsv", repo_type="dataset")
        frame = pd.read_csv(path, sep="\t", dtype=str, encoding="utf-8")
        # Answers are whole numbers, some stored as "18.0"; the strict accuracy check compares strings.
        return [
            {"id": f"afrimgsm-kin-{i}", "question": q, "answer": a.strip().removesuffix(".0")}
            for i, (q, a) in enumerate(zip(frame["question"], frame["answer_number"], strict=True))
        ]
    if spec == "gsm8k-en":
        frame = pd.read_parquet(hf_hub_download(GSM8K, "main/test-00000-of-00001.parquet", repo_type="dataset"))
        return [
            {"id": f"gsm8k-test-{i}", "question": q, "answer": final_answer(a)}
            for i, (q, a) in enumerate(zip(frame["question"], frame["answer"], strict=True))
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


class LocalModel:
    """A chat model on the local GPU, sampled in batches with transformers."""

    def __init__(self, name: str, batch_size: int) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
        self.batch_size = batch_size

    def sample(self, system: str, questions: list[str], seed: int, sampling: dict) -> list[dict]:
        torch.manual_seed(seed)
        replies = []
        for start in range(0, len(questions), self.batch_size):
            prompts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": question}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for question in questions[start : start + self.batch_size]
            ]
            batch = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                output = self.model.generate(
                    **batch,
                    do_sample=True,
                    temperature=sampling["temperature"],
                    top_p=sampling["top_p"],
                    max_new_tokens=sampling["max_tokens"],
                )
            for tokens in output[:, batch["input_ids"].shape[1] :]:
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                replies.append({"text": text, "tokens": len(self.tokenizer(text)["input_ids"])})
        return replies


async def sample_items(args: argparse.Namespace, task: dict, items: list[dict]) -> list[tuple[dict, int, dict]]:
    """Every (item, seed, reply): from the server at ``--base-url``, or from ``args.local`` when there is none."""
    sampling, system = task["sampling"], task["system_prompt"]
    if args.base_url is None:
        return [
            (item, seed, reply)
            for seed in sampling["seeds"]
            for item, reply in zip(
                items, args.local.sample(system, [item["question"] for item in items], seed, sampling), strict=True
            )
        ]
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=4, timeout=600)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(item: dict, seed: int) -> tuple[dict, int, dict]:
        async with semaphore:
            return item, seed, await sample(client, args.model, system, item["question"], seed, sampling)

    return await asyncio.gather(*(one(item, seed) for seed in sampling["seeds"] for item in items))


async def evaluate(args: argparse.Namespace) -> dict:
    task = yaml.safe_load(TASK.read_text(encoding="utf-8"))
    if args.system_prompt is not None:
        task["system_prompt"] = args.system_prompt
    sampling = task["sampling"]
    (spec,) = (term for term in task["rewards"] if term["source"] == LanguageTerm.source)
    language = LanguageTerm(**{k: v for k, v in spec.items() if k not in ("source", "weight")})
    if args.base_url is None:
        args.local = LocalModel(args.model, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    summary: dict = {"model": args.model, "system_prompt": task["system_prompt"], "sampling": sampling, "datasets": {}}

    for spec in args.data:
        items = load_items(spec)[: args.limit]
        rows = [
            {
                **item,
                "seed": seed,
                **reply,
                "correct": accuracy_reward([reply["text"]], [item["answer"]])[0],
                "language": language.score(reply["text"]),
            }
            for item, seed, reply in await sample_items(args, task, items)
        ]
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
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible server (vLLM's /v1); omit to run locally")
    parser.add_argument("--model", required=True, help="Hub ID or checkpoint path, or the name the server serves")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--data", nargs="+", default=["afrimgsm-kin", "fresh:2026:300"])
    parser.add_argument("--output", type=Path, required=True, help="folder for per-item replies and summary.json")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items of each dataset")
    parser.add_argument("--concurrency", type=int, default=64, help="requests in flight to the server")
    parser.add_argument("--batch-size", type=int, default=64, help="prompts per local generate call")
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="replaces task.yaml's prompt, e.g. its english_system_prompt for gsm8k-en",
    )
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == "__main__":
    main()
