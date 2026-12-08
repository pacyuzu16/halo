#!/usr/bin/env python
"""Check that no eval question is in the training data: exact matches after normalizing case, punctuation and spaces,
and near duplicates by the Jaccard similarity of word 5-gram sets. The training side is every translated question of
the dataset's ``translations`` config, in Kinyarwanda and in English, a superset of what SFT and GRPO saw.

    python scripts/kinyamath/check_overlap.py --output results/overlap.json

Eval sets are named as ``evaluate.py --data`` names them; English ones are compared with the English questions.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

from scripts.kinyamath.evaluate import load_items

DATASET = "pacyuzu/kinyamath-gsm8k-rw"
NGRAM = 5
# Similarity at or above which a pair is reported as a near duplicate.
NEAR_DUPLICATE = 0.5
ENGLISH_SETS = {"gsm8k-en"}


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def ngrams(text: str) -> frozenset[tuple[str, ...]]:
    words = normalize(text).split()
    return frozenset(tuple(words[i : i + NGRAM]) for i in range(max(len(words) - NGRAM + 1, 1)))


class TrainIndex:
    """The training questions, indexed by exact text and by word n-gram for nearest-neighbour lookup."""

    def __init__(self, questions: list[str]) -> None:
        self.questions = questions
        self.exact = {normalize(q) for q in questions}
        self.grams = [ngrams(q) for q in questions]
        self.postings = defaultdict(list)
        for i, grams in enumerate(self.grams):
            for gram in grams:
                self.postings[gram].append(i)

    def nearest(self, question: str) -> tuple[float, int | None]:
        """The highest Jaccard similarity to any training question sharing an n-gram, and that question's index."""
        grams = ngrams(question)
        candidates = {i for gram in grams for i in self.postings.get(gram, ())}
        best, best_i = 0.0, None
        for i in candidates:
            score = len(grams & self.grams[i]) / len(grams | self.grams[i])
            if score > best:
                best, best_i = score, i
        return best, best_i


def check(items: list[dict], index: TrainIndex) -> dict:
    exact = sum(normalize(item["question"]) in index.exact for item in items)
    scored = sorted(((*index.nearest(item["question"]), item) for item in items), key=lambda row: -row[0])
    near = [row for row in scored if row[0] >= NEAR_DUPLICATE]
    return {
        "items": len(items),
        "exact_matches": exact,
        f"near_duplicates_at_{NEAR_DUPLICATE}": len(near),
        "max_similarity": round(scored[0][0], 3) if scored else 0.0,
        "closest": [
            {"similarity": round(score, 3), "eval": item["question"], "train": index.questions[i]}
            for score, i, item in scored[:3]
            if i is not None
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", default=["afrimgsm-kin", "fresh:2026:300", "gsm8k-en"])
    parser.add_argument("--translations", type=Path, help="local translations.jsonl; default: the Hub dataset's")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.translations or hf_hub_download(DATASET, "data/translations.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
    kinyarwanda = TrainIndex([row["question"] for row in rows])
    english = TrainIndex([row["question_en"] for row in rows if row.get("question_en")])
    report = {spec: check(load_items(spec), english if spec in ENGLISH_SETS else kinyarwanda) for spec in args.data}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for spec, result in report.items():
        print(spec, {key: value for key, value in result.items() if key != "closest"})


if __name__ == "__main__":
    main()
