#!/usr/bin/env python
"""Upload the translated Kinyarwanda GSM8K data to a private Hugging Face dataset repo: ``train`` holds the SFT chat
rows the recipe trains on, ``translations`` every kept translation with its English source. HF_TOKEN must be set.

    python scripts/kinyamath/publish_dataset.py --repo pacyuzu16/kinyamath-gsm8k-rw --sft sft_rows.jsonl \
        --translations train_kin_nllb.jsonl --card dataset_card.md
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--translations", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True, help="README.md with the dataset card's YAML header")
    args = parser.parse_args()
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    for local, remote in (
        (args.card, "README.md"),
        (args.sft, "data/train.jsonl"),
        (args.translations, "data/translations.jsonl"),
    ):
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=args.repo, repo_type="dataset")
    print(f"https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
