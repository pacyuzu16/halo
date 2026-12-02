#!/usr/bin/env python
"""The ``language`` reward term: prose in the target language scores high, another language or a farmed score
(gibberish, one word looped, a bare boxed number) scores low, and the term parses and runs as a TRL reward."""

import pytest

from halo.rewards.graders.language import LanguageTerm, language_score, load_lexicon, words
from halo.rewards.graders.verifiable import RLVR_GRADERS, RLVR_REWARD_SOURCES
from halo.rewards.terms import parse_reward_terms
from halo.rewards.trl_reward_functions import build_trl_reward_functions

KINYARWANDA = (
    "Jane afite inkoko zitera amagi cumi n'atandatu buri munsi. Arya amagi atatu mu gitondo, kandi akoresha amagi "
    "ane gukora imigati. Asigaranye amagi icyenda, ayagurisha ku isoko ku mafaranga abiri buri igi. "
    "Rero yinjiza amafaranga cumi n'umunani buri munsi. \\boxed{18}"
)
ENGLISH = (
    "Jane's ducks lay sixteen eggs every day. She eats three for breakfast and bakes muffins with four. She sells "
    "the remaining nine eggs at the market for two dollars each, so she makes eighteen dollars a day. \\boxed{18}"
)


@pytest.fixture(scope="module")
def term():
    return LanguageTerm()


def test_kinyarwanda_scores_high_and_english_scores_zero(term):
    assert term.score(KINYARWANDA) > 0.8
    assert term.score(ENGLISH) == 0.0


def test_mixed_language_scores_between(term):
    mixed = KINYARWANDA.split(". ")[0] + ". " + ENGLISH
    assert 0.0 < term.score(mixed) < term.score(KINYARWANDA)


def test_farmed_scores_stay_low(term):
    """A score the policy could farm without writing Kinyarwanda: a looped word, gibberish, or no prose at all."""
    assert term.score("kandi " * 60) < 0.2
    assert term.score("xqzv plorr umbbt kkwe zzan qeerf vvbo tluu mmrx " * 5) < 0.2
    assert term.score("\\boxed{18}") == 0.0
    assert term.score("16 - 3 - 4 = 9, 9 * 2 = 18 $9 \\times 2$ \\boxed{18}") == 0.0


def test_words_drop_math_and_split_apostrophes():
    assert words("N'inka $3 \\times 4$ \\boxed{12} metero 5km") == ["inka", "metero"]


def test_score_formula_on_toy_lexicons():
    target, others = frozenset({"aa", "bb", "cc"}), frozenset({"xx"})
    knobs = {"min_words": 2, "full_coverage": 0.5, "full_variety": 0.3}
    assert language_score("aa bb cc", target, others, **knobs) == 1.0
    assert language_score("aa bb xx xx", target, others, **knobs) == pytest.approx(0.5)  # purity 2/4
    assert language_score("aa bb zz zz zz zz", target, others, **knobs) == pytest.approx(2 / 6 / 0.5)  # coverage 2/6
    assert language_score("aa", target, others, **knobs) == 0.0  # under min_words


def test_parses_from_config_and_runs_as_a_trl_reward():
    terms = parse_reward_terms(
        [{"source": "accuracy"}, {"source": "language", "weight": 0.5, "against": ["eng"]}], RLVR_REWARD_SOURCES
    )
    assert isinstance(terms[1], LanguageTerm) and terms[1].against == ("eng",)
    functions, weights = build_trl_reward_functions(terms, RLVR_GRADERS, reference_column="answer")
    assert weights == [1.0, 0.5]
    completions = [[{"role": "assistant", "content": KINYARWANDA}], [{"role": "assistant", "content": ENGLISH}]]
    scores = functions[1](prompts=[[], []], completions=completions, answer=["18", "18"])
    assert scores[0] > 0.8 and scores[1] == 0.0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"language": "xyz"}, "no word list for language 'xyz'"),
        ({"against": ["kin"]}, "other than 'kin'"),
        ({"against": []}, "other than 'kin'"),
        ({"min_words": 0}, "min_words"),
        ({"full_coverage": 0.0}, "full_coverage"),
    ],
)
def test_bad_options_raise(options, message):
    with pytest.raises(ValueError, match=message):
        LanguageTerm(**options)


def test_shipped_word_lists_do_not_overlap():
    assert not load_lexicon("kin") & load_lexicon("eng")
