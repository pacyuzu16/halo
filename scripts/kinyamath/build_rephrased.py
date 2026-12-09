#!/usr/bin/env python
"""Pick one MetaMathQA rephrasing per GSM8K training question, in GSM8K's own layout, for translate_nllb.py.

MetaMathQA's ``GSM_Rephrased`` rows reword GSM8K training questions and keep the original beside them. A question
in the validation set (the dataset's ``validation`` config) is left out with all its rephrasings, so validation
stays unseen. Each kept row's id names the GSM8K question it rewords.

    python scripts/kinyamath/build_rephrased.py --output rephrased.parquet
    python scripts/kinyamath/translate_nllb.py --input rephrased.parquet --output rephrased_kin_nllb.jsonl
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

METAMATH = "meta-math/MetaMathQA"
GSM8K = "openai/gsm8k"
DATASET = "pacyuzu/kinyamath-gsm8k-rw"
# MetaMathQA closes a GSM8K-style answer with "#### N" and then repeats it as "The answer is: N".
_ANSWER_TAIL_RE = re.compile(r"\n?The answer is:.*\Z", re.S)


def build_rows(metamath: list[dict], gsm8k_questions: list[str], held_out: set[int]) -> list[dict]:
    """The first rephrasing of each GSM8K training question outside ``held_out``, with its GSM8K index."""
    index_of = {question.strip(): i for i, question in enumerate(gsm8k_questions)}
    rows, seen = [], set()
    for item in metamath:
        if item["type"] != "GSM_Rephrased":
            continue
        i = index_of.get(item["original_question"].strip())
        answer = _ANSWER_TAIL_RE.sub("", item["response"]).strip()
        if i is None or i in held_out or i in seen or "####" not in answer:
            continue
        seen.add(i)
        rows.append({"id": f"metamath-rephrased-{i}", "question": item["query"].strip(), "answer": answer})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metamath = json.loads(Path(hf_hub_download(METAMATH, "MetaMathQA-395K.json", repo_type="dataset")).read_text())
    gsm8k = pd.read_parquet(hf_hub_download(GSM8K, "main/train-00000-of-00001.parquet", repo_type="dataset"))
    validation = Path(hf_hub_download(DATASET, "data/validation.jsonl", repo_type="dataset")).read_text("utf-8")
    held_out = {int(json.loads(line)["id"].rsplit("-", 1)[1]) for line in validation.splitlines() if line}
    rows = build_rows(metamath, list(gsm8k["question"]), held_out)
    pd.DataFrame(rows).to_parquet(args.output, index=False)
    print(f"{len(rows)} rephrased questions; {len(held_out)} validation questions left out")


if __name__ == "__main__":
    main()
