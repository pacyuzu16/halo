"""The ``language`` reward term: how much of a completion's prose is written in a target language, read against
frequency word lists (``lexicons/<code>.txt``) of that language and of the languages it competes with."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from halo.config_validation import require_finite, require_int
from halo.rewards.graders.matching import completion_text
from halo.rewards.terms import RewardTerm

LEXICON_DIR = Path(__file__).parent / "lexicons"

# LaTeX commands and inline math carry no language; ``\boxed{42}`` and ``$3 \times 4$`` would otherwise count as words.
_MATH_RE = re.compile(r"\$[^$]*\$|\\[a-zA-Z]+")
# Letters only, two or more: digits, units glued to digits and the single letters an apostrophe splits off
# (Kinyarwanda ``n'inka`` -> ``inka``) are not words.
_WORD_RE = re.compile(r"(?<!\d)[^\W\d_]{2,}")


def words(text: str) -> list[str]:
    """The lower-cased words of ``text``, math and LaTeX removed."""
    return _WORD_RE.findall(_MATH_RE.sub(" ", text).lower())


def load_lexicon(code: str, directory: Path = LEXICON_DIR) -> frozenset[str]:
    path = directory / f"{code}.txt"
    if not path.is_file():
        raise ValueError(
            f"no word list for language {code!r} at {path}; build one with scripts/kinyamath/build_lexicons.py "
            f"or point lexicon_dir at a folder holding {code}.txt"
        )
    return frozenset(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def language_score(
    text: str,
    target: frozenset[str],
    others: frozenset[str],
    *,
    min_words: int,
    full_coverage: float,
    full_variety: float,
) -> float:
    """Score in ``[0, 1]``: the share of recognized words that are the target's, scaled down when few words are
    recognized at all (gibberish) or when the target's words repeat (one word looped to farm the score).
    Fewer than ``min_words`` words score 0, so a bare number cannot earn it."""
    tokens = words(text)
    if len(tokens) < min_words:
        return 0.0
    hits = [token for token in tokens if token in target]
    known = len(hits) + sum(token in others for token in tokens)
    if not hits:
        return 0.0
    purity = len(hits) / known
    coverage = known / len(tokens)
    variety = len(set(hits)) / len(hits)
    return purity * min(1.0, coverage / full_coverage) * min(1.0, variety / full_variety)


@dataclass(frozen=True, kw_only=True)
class LanguageTerm(RewardTerm):
    """The completion's prose is in ``language`` rather than any of ``against`` (each an ISO 639-3 code with a word
    list), scored by :func:`language_score`."""

    source: ClassVar[str] = "language"

    name: str = "language"
    language: str = "kin"
    against: tuple[str, ...] = ("eng",)
    min_words: int = 8
    full_coverage: float = 0.5
    full_variety: float = 0.3
    lexicon_dir: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        # A YAML list arrives as a list; a tuple keeps the frozen term hashable.
        object.__setattr__(self, "against", tuple(self.against))
        require_int(self.owner, ge=1, min_words=self.min_words)
        require_finite(self.owner, gt=0, le=1, full_coverage=self.full_coverage, full_variety=self.full_variety)
        if not self.against or self.language in self.against:
            raise ValueError(f"{self.owner}: 'against' lists at least one language other than {self.language!r}")
        directory = LEXICON_DIR if self.lexicon_dir is None else Path(self.lexicon_dir)
        others = frozenset().union(*(load_lexicon(code, directory) for code in self.against))
        # Not fields: a config cannot set them, and the term compares by its options.
        object.__setattr__(self, "target_words", load_lexicon(self.language, directory))
        object.__setattr__(self, "other_words", others)

    def score(self, text: str) -> float:
        return language_score(
            text,
            self.target_words,
            self.other_words,
            min_words=self.min_words,
            full_coverage=self.full_coverage,
            full_variety=self.full_variety,
        )


def build_language_grader(term: LanguageTerm):
    def grader(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [term.score(completion_text(completion)) for completion in completions]

    return grader
