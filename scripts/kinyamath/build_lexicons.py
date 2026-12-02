#!/usr/bin/env python
"""Build the word lists the ``language`` reward term reads (``halo/rewards/graders/lexicons/<code>.txt``).

Each list holds a language's most frequent words, one per line, most frequent first. A word in both lists stays only
in the language whose corpus uses it ``--dominance`` times more often; otherwise it is dropped from both, so shared
tokens (names, units, loanwords) count for neither language, while stray English rows in a Kinyarwanda corpus do not
take ``the`` away from English.

    python scripts/kinyamath/build_lexicons.py \
        --kin corpus.tsv:0 mbaza.csv:rw --eng corpus.tsv:1 gsm8k_train.parquet:question

A source is ``<file>:<column>``: a column name, or a 0-based index for a headerless .tsv. Text that is not UTF-8 is
read as Windows-1252, the encoding some Kinyarwanda corpora ship in.
"""

import argparse
import io
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from halo.rewards.graders.language import LEXICON_DIR, words


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_column(source: str) -> list[str]:
    name, _, column = source.rpartition(":")
    if not name:
        raise SystemExit(f"{source!r}: expected <file>:<column>")
    path = Path(name)
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix == ".jsonl":
        frame = pd.DataFrame(json.loads(line) for line in read_text(path).splitlines() if line)
    elif path.suffix == ".tsv" and column.isdigit():
        frame = pd.read_csv(io.StringIO(read_text(path)), sep="\t", header=None, quoting=3)
        column = int(column)
    elif path.suffix in (".csv", ".tsv"):
        frame = pd.read_csv(io.StringIO(read_text(path)), sep="\t" if path.suffix == ".tsv" else ",")
    else:
        raise SystemExit(f"{path}: unsupported file type {path.suffix}")
    return frame[column].dropna().astype(str).tolist()


def count(sources: list[str]) -> Counter:
    counts: Counter = Counter()
    for source in sources:
        for text in read_column(source):
            counts.update(words(text))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kin", nargs="+", required=True, help="Kinyarwanda sources, <file>:<column>")
    parser.add_argument("--eng", nargs="+", required=True, help="English sources, <file>:<column>")
    parser.add_argument("--size", type=int, default=20000, help="words kept per language")
    parser.add_argument("--min-count", type=int, default=2, help="drop words seen fewer times")
    parser.add_argument(
        "--dominance", type=float, default=5.0, help="relative-frequency ratio that keeps a shared word"
    )
    parser.add_argument("--out", type=Path, default=LEXICON_DIR)
    args = parser.parse_args()

    counts = {"kin": count(args.kin), "eng": count(args.eng)}
    totals = {code: sum(c.values()) for code, c in counts.items()}
    ranked = {code: [w for w, n in c.most_common() if n >= args.min_count][: args.size] for code, c in counts.items()}
    shared = set(ranked["kin"]) & set(ranked["eng"])

    def owner(word: str) -> str | None:
        kin, eng = (counts[code][word] / totals[code] for code in ("kin", "eng"))
        return "kin" if kin >= args.dominance * eng else "eng" if eng >= args.dominance * kin else None

    owners = {word: owner(word) for word in shared}
    args.out.mkdir(parents=True, exist_ok=True)
    for code, top in ranked.items():
        kept = [w for w in top if w not in shared or owners[w] == code]
        (args.out / f"{code}.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
        dropped = sum(owners[w] != code for w in shared)
        print(f"{code}: {len(kept)} words ({dropped} shared words dropped) -> {args.out / f'{code}.txt'}")


if __name__ == "__main__":
    main()
